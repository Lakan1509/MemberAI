import json
import sqlite3
from contextlib import closing

from fastapi.testclient import TestClient
import pytest

from memberai.api import Circuit, create_app, variant
from memberai.experiment import summarize
from memberai.replay import make_stub


class Catalog:
    def recommend(self, user, genre, count):
        self.genre = genre
        return [dict(item_id=i, title=str(i), genres=["Comedy"], score=.8) for i in (1, 2, 3)]


class SessionStore:
    genre = None

    async def get(self, key):
        return self.genre

    async def set(self, key, genre, ex):
        self.genre = genre


@pytest.fixture(autouse=True)
def event_file(monkeypatch, tmp_path):
    monkeypatch.setenv("EVENT_DB", str(tmp_path / "event.sqlite"))
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    monkeypatch.delenv("REDIS_URL", raising=False)
    return tmp_path / "event.sqlite"


def payload(arm="treatment"):
    return dict(request_id="req", user_id=next(i for i in range(1, 100) if variant(i) == arm),
                context_query="private intent", top_k=2, latency_budget_ms=150)


@pytest.mark.parametrize("mode,order,reason", [
    ("valid", [3, 2], None), ("invalid", [1, 2], "invalid_output"), ("timeout", [1, 2], "timeout"),
])
def test_treatment(mode, order, reason):
    with TestClient(create_app(Catalog(), make_stub(mode))) as client:
        response = client.post("/v1/recommendations", json=payload())
        assert response.status_code == 200
        result = response.json()
        assert result["fallback"] == reason
        assert [i["item_id"] for i in result["items"]] == order
        assert "memberai_recommend_seconds_bucket" in client.get("/metrics").text


def test_idempotent_exposures_and_clicks(event_file):
    request = payload("control")
    catalog = Catalog()
    with TestClient(create_app(catalog, session_store=SessionStore())) as client:
        response = client.post("/v1/recommendations", json=request)
        assert response.json()["variant"] == "control"
        assert client.post("/v1/recommendations", json=request).json() == response.json()
        assert client.post("/v1/recommendations", json=dict(request, top_k=1)).status_code == 409
        event = dict(request_id="req", user_id=request["user_id"], item_id=1)
        assert client.post("/v1/events/click", json=dict(event, item_id=3)).status_code == 422
        assert client.post("/v1/events/click", json=dict(event, user_id=999)).status_code == 404
        for _ in range(2):
            assert client.post("/v1/events/click", json=event).status_code == 204
        assert client.post("/v1/recommendations", json=dict(request, request_id="new")).status_code == 200
        assert catalog.genre == "Comedy"
    with closing(sqlite3.connect(event_file)) as db:
        assert db.execute("SELECT COUNT(*) FROM clicks").fetchone()[0] == 1
        assert db.execute("SELECT COUNT(*) FROM exposures").fetchone()[0] == 2
        assert "private intent" not in json.dumps(db.execute("SELECT * FROM exposures").fetchall())
    assert summarize(event_file)["control"]["exposure_ctr"] == .5


def test_strict_contract_and_missing_upstream():
    with TestClient(create_app(Catalog())) as client:
        assert client.post("/v1/recommendations", json=dict(payload(), user_id="1")).status_code == 422
        assert client.post("/v1/recommendations", json=dict(payload(), extra=1)).status_code == 422
        assert client.post("/v1/recommendations", json=payload()).json()["fallback"] == "disabled"


def test_circuit_trip_and_recovery():
    breaker = Circuit(threshold=2, cooldown=5)
    first = breaker.begin()
    breaker.finish(first, False)
    breaker.finish(breaker.begin(), False)
    assert breaker.begin() is None
    breaker.finish(first, True)
    assert breaker.begin() is None
    breaker.until -= 10
    probe = breaker.begin()
    assert probe is not None and breaker.begin() is None
    breaker.finish(probe, True)
    assert breaker.begin() is not None
