import asyncio
from contextlib import asynccontextmanager, closing
import hashlib
import os
import sqlite3
from typing import Annotated, Literal

from fastapi import FastAPI, HTTPException, Response
import httpx
from prometheus_client import generate_latest, CONTENT_TYPE_LATEST
from pydantic import BaseModel, ConfigDict, Field
from redis.asyncio import Redis
from redis.exceptions import RedisError

from app.ab_testing.router import ARM_NAMES, EXPERIMENT, Variant, log_exposure, variant
from app.orchestrator.llm_reranker import Circuit, Fallback, rerank
from app.observability.metrics import ServingMetrics
from app.recsys.service import TwoStageRecSysService, rank

Identifier = Annotated[str, Field(min_length=1, max_length=80, pattern=r"^[a-zA-Z0-9_-]+$")]
PositiveId = Annotated[int, Field(gt=0, le=2**53 - 1)]


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Recommend(Contract):
    request_id: Identifier
    user_id: PositiveId
    context_query: Annotated[str, Field(max_length=500)] = ""
    top_k: Annotated[int, Field(ge=1, le=10)] = 5
    latency_budget_ms: Annotated[int, Field(ge=20, le=2000)] = 250


class Movie(Contract):
    item_id: PositiveId
    title: str
    genres: list[str]
    score: Annotated[float, Field(ge=0, le=1)]


class OnlineMovie(Movie):
    rationale: Annotated[str, Field(min_length=1, max_length=160)] | None = None


class Recommendations(Contract):
    request_id: Identifier
    experiment_id: Literal["llm_rerank_v1"] = EXPERIMENT
    variant: Variant
    fallback: Fallback | None = None
    items: list[OnlineMovie]


class LegacyRecommendations(Recommendations):
    items: list[Movie]


class OnlineRecommendation(Contract):
    request_id: Identifier
    user_id: PositiveId
    experiment_id: Literal["llm_rerank_v1"]
    variant: Literal["control_recsys", "treatment_llm_orchestrated"]
    fallback_triggered: bool
    serving_latency_ms: Annotated[float, Field(ge=0)]
    items: list[OnlineMovie]


class Click(Contract):
    request_id: Identifier
    user_id: PositiveId
    item_id: PositiveId


class EventStore:
    def __init__(self, path):
        self.path = path
        with closing(self.connect()) as db, db:
            db.executescript("""
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS exposures (
                    id TEXT PRIMARY KEY, user INTEGER, request TEXT,
                    response TEXT, timestamp TEXT DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS clicks (
                    exposure TEXT, item INTEGER, timestamp TEXT DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY(exposure, item)
                );
            """)

    def connect(self):
        return sqlite3.connect(self.path, timeout=0.1)

    def read(self, request):
        with closing(self.connect()) as db:
            row = db.execute("SELECT request,response FROM exposures WHERE id=?",
                             (request.request_id,)).fetchone()
        if row and row[0] != fingerprint(request):
            raise HTTPException(409, "Request ID already used")
        return Recommendations.model_validate_json(row[1]) if row else None

    def expose(self, request, response):
        # Omit free-text intent from telemetry. Hash the canonical request for replay detection.
        with closing(self.connect()) as db, db:
            insert = db.execute("INSERT OR IGNORE INTO exposures(id,user,request,response) VALUES(?,?,?,?)",
                       (request.request_id, request.user_id, fingerprint(request),
                        response.model_dump_json()))
        if insert.rowcount:
            log_exposure(request.request_id, request.user_id, response.variant)
        return self.read(request), bool(insert.rowcount)

    def click(self, event):
        with closing(self.connect()) as db, db:
            row = db.execute("SELECT response FROM exposures WHERE id=? AND user=?",
                             (event.request_id, event.user_id)).fetchone()
            if not row:
                raise HTTPException(404, "Exposure not found")
            exposed = Recommendations.model_validate_json(row[0]).items
            movie = next((item for item in exposed if item.item_id == event.item_id), None)
            if movie is None:
                raise HTTPException(422, "Item was not exposed")
            db.execute("INSERT OR IGNORE INTO clicks(exposure,item) VALUES(?,?)",
                       (event.request_id, event.item_id))
            return movie.genres[0] if movie.genres else ""


def fingerprint(request):
    return hashlib.sha256(request.model_dump_json().encode()).hexdigest()


def create_app(catalog=None, client=None, session_store=None, *, event_db=None, enable_redis=True):
    telemetry = ServingMetrics()

    @asynccontextmanager
    async def lifespan(app):
        app.state.catalog = catalog or TwoStageRecSysService(os.getenv("ARTIFACT_DIR", "artifacts"))
        app.state.events = EventStore(event_db or os.getenv("EVENT_DB", "events.sqlite"))
        app.state.circuit = Circuit()
        app.state.slots = asyncio.Semaphore(8)
        redis_url = os.getenv("REDIS_URL") if enable_redis else None
        owned_redis = Redis.from_url(redis_url, decode_responses=True) if redis_url and session_store is None else None
        app.state.redis = session_store if session_store is not None else owned_redis
        base = os.getenv("LLM_BASE_URL")
        secret = os.getenv("LLM_API_KEY")
        owned_client = httpx.AsyncClient(base_url=base.rstrip("/") + "/",
                                        headers={"Authorization": f"Bearer {secret}"} if secret else {},
                                        limits=httpx.Limits(max_connections=16),
                                        trust_env=False) if base and client is None else None
        app.state.llm = client if client is not None else owned_client
        try:
            yield
        finally:
            if owned_client is not None:
                await owned_client.aclose()
            if owned_redis is not None:
                await owned_redis.aclose()

    app = FastAPI(title="MemberAI", version="1.0.0", lifespan=lifespan)

    @app.get("/healthz")
    async def health():
        return {"status": "ready"}

    @app.get("/health")
    async def health_compat():
        return {"status": "ok"}

    @app.get("/metrics")
    async def metrics():
        return Response(generate_latest(telemetry.registry), headers={"Content-Type": CONTENT_TYPE_LATEST})

    async def serve(request: Recommend):
        state = app.state
        arm = variant(request.user_id)
        loop = asyncio.get_running_loop()
        deadline = loop.time() + request.latency_budget_ms / 1000
        with telemetry.latency.labels(arm).time():
            try:
                async with asyncio.timeout_at(deadline):
                    previous = await asyncio.to_thread(state.events.read, request)
                    if previous:
                        return previous
                    genre = ""
                    if state.redis is not None:
                        try:
                            async with asyncio.timeout(min(.015, request.latency_budget_ms / 4000)):
                                genre = await state.redis.get(f"memberai:genre:{request.user_id}") or ""
                        except (TimeoutError, RedisError):
                            telemetry.session_errors.labels("read").inc()
                    async with state.slots:
                        items = await asyncio.to_thread(rank, state.catalog, request.user_id, genre)
                        reason = None
                        if arm == "treatment" and request.context_query and items:
                            if state.llm is None:
                                reason = "disabled"
                            else:
                                items, reason = await rerank(state.llm, os.getenv("LLM_MODEL", "memberai"),
                                                             state.circuit, items, request.context_query, deadline,
                                                             min(.045, request.latency_budget_ms / 3000))
                    response = Recommendations(request_id=request.request_id, variant=arm,
                                               fallback=reason, items=[OnlineMovie(**item) for item in items[:request.top_k]])
                    committed, inserted = await asyncio.to_thread(state.events.expose, request, response)
                    if inserted:
                        telemetry.exposures.labels(EXPERIMENT, ARM_NAMES[arm]).inc()
                        if committed.fallback:
                            telemetry.fallbacks.labels(committed.fallback).inc()
                            telemetry.llm_fallbacks.labels(EXPERIMENT).inc()
                    return committed
            except TimeoutError as exc:
                raise HTTPException(504, "Recommendation deadline exceeded") from exc
            except sqlite3.OperationalError as exc:
                raise HTTPException(503, "Event store unavailable") from exc

    @app.post("/v1/recommendations", response_model=LegacyRecommendations)
    async def recommend(request: Recommend):
        started = asyncio.get_running_loop().time()
        response = await serve(request)
        observe(response, started)
        return response.model_dump(exclude={"items": {"__all__": {"rationale"}}})

    def observe(response, started):
        elapsed = (asyncio.get_running_loop().time() - started) * 1000
        telemetry.outcomes.labels(ARM_NAMES[response.variant], str(bool(response.fallback)).lower()).observe(elapsed)
        return round(elapsed, 2)

    @app.post("/v1/recommend", response_model=OnlineRecommendation)
    async def recommend_online(request: Recommend):
        started = asyncio.get_running_loop().time()
        response = await serve(request)
        return OnlineRecommendation(
            request_id=response.request_id, user_id=request.user_id, experiment_id=response.experiment_id,
            variant=ARM_NAMES[response.variant], fallback_triggered=response.fallback is not None,
            serving_latency_ms=observe(response, started), items=response.items,
        )

    @app.post("/v1/events/click", status_code=204)
    async def click(event: Click):
        try:
            genre = await asyncio.to_thread(app.state.events.click, event)
        except sqlite3.OperationalError as exc:
            raise HTTPException(503, "Event store unavailable") from exc
        if app.state.redis is not None and genre:
            try:
                async with asyncio.timeout(.025):
                    await app.state.redis.set(f"memberai:genre:{event.user_id}", genre, ex=1800)
            except (TimeoutError, RedisError):
                telemetry.session_errors.labels("write").inc()
        return Response(status_code=204)

    return app


app = create_app()
