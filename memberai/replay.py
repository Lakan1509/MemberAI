"""Replay trusted, consented JSONL requests against an isolated app and event database."""
import argparse
import asyncio
from contextlib import nullcontext
import json
import os
import tempfile
from pathlib import Path
import time

import httpx
import numpy as np

from memberai.api import create_app, variant


def make_stub(mode):
    async def respond(request):
        if mode == "timeout":
            await asyncio.sleep(2)
        candidates = json.loads(json.loads(request.content)["messages"][1]["content"])["candidates"]
        ids = [item["item_id"] for item in reversed(candidates)]
        content = json.dumps({"item_ids": ids}) if mode != "invalid" else "malformed"
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})
    return httpx.AsyncClient(base_url="http://model/v1/", transport=httpx.MockTransport(respond))


def fixtures(count):
    users = {arm: [u for u in range(1, 6041) if variant(u) == arm]
             for arm in ("control", "treatment")}
    return [{"request_id": f"replay-{i}", "user_id": users[arm][i // 2 % len(users[arm])],
             "context_query": "a light science fiction comedy", "top_k": 10,
             "latency_budget_ms": 150}
            for i in range(count) for arm in [("control", "treatment")[i % 2]]]


async def replay(requests, mode, concurrency):
    # Shadow runs never touch the primary event database or Redis.
    os.environ.pop("REDIS_URL", None)
    with tempfile.TemporaryDirectory() as tmp:
        os.environ["EVENT_DB"] = str(Path(tmp) / "shadow.sqlite")
        context = nullcontext(None) if mode == "real" else make_stub(mode)
        async with context as upstream:
            app = create_app(client=upstream)
            async with app.router.lifespan_context(app):
                async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                             base_url="http://shadow") as client:
                    work = iter(requests)
                    results = []

                    async def worker():
                        for payload in work:
                            start = time.perf_counter()
                            response = await client.post("/v1/recommendations", json=payload)
                            elapsed = (time.perf_counter() - start) * 1000
                            results.append((variant(payload["user_id"]), response.status_code,
                                            elapsed, response.json().get("fallback")))

                    start = time.perf_counter()
                    await asyncio.gather(*(worker() for _ in range(concurrency)))
                    seconds = time.perf_counter() - start
    summary = {}
    for arm in ("control", "treatment"):
        samples = [(code, ms, fallback) for group, code, ms, fallback in results if group == arm]
        if samples:
            summary[arm] = dict(
                count=len(samples),
                latency_ms=dict(zip(("p50", "p95", "p99"), np.percentile([s[1] for s in samples], [50, 95, 99]).round(3))),
                statuses={str(code): sum(s[0] == code for s in samples) for code in sorted({s[0] for s in samples})},
                fallbacks={r: sum(s[2] == r for s in samples) for r in sorted({s[2] for s in samples if s[2]})})
    return dict(mode=mode, concurrency=concurrency, requests_per_second=round(len(results) / seconds, 2), arms=summary)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path)
    parser.add_argument("--count", type=int, default=400)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--mode", choices=["valid", "timeout", "invalid", "real"], default="valid")
    args = parser.parse_args()
    if args.count < 1 or args.concurrency < 1:
        parser.error("count and concurrency must be positive")
    if args.mode == "real" and not os.getenv("LLM_BASE_URL"):
        parser.error("--mode real requires LLM_BASE_URL")
    requests = ([json.loads(line) for line in args.input.read_text().splitlines() if line.strip()]
                if args.input else fixtures(args.count))
    print(json.dumps(asyncio.run(replay(requests, args.mode, args.concurrency)), indent=2))


if __name__ == "__main__":
    main()
