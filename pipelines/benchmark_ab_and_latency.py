"""Benchmark the serving path with deterministic synthetic LLM delays."""
import argparse
import asyncio
from collections import Counter
import json
from pathlib import Path
import random
import tempfile
from time import perf_counter

import httpx
import numpy as np
from prometheus_client.parser import text_string_to_metric_families

from app.ab_testing.router import ARM_NAMES, variant
from app.api.main import create_app
from app.recsys.service import TwoStageRecSysService
from memberai.replay import fixtures

SCENARIOS = {"baseline": 0.0, "tail": .15, "outage": 1.0}


class SimulatedModel:
    def __init__(self, spike_rate):
        self.spike_rate = spike_rate
        self.random = random.Random(42)
        self.calls = 0
        self.spikes = 0

    async def respond(self, request):
        self.calls += 1
        spike = self.random.random() < self.spike_rate
        self.spikes += int(spike)
        await asyncio.sleep(.350 if spike else .045)
        candidates = json.loads(json.loads(request.content)["messages"][1]["content"])["candidates"]
        content = json.dumps({"item_ids": [item["item_id"] for item in reversed(candidates)]})
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})


def summarize(samples):
    successes = [sample for sample in samples if sample[0] == 200]
    latencies = np.percentile([row[1] for row in samples], [50, 95, 99])
    fallbacks = sum(row[2] for row in successes)
    return {
        "requests": len(samples),
        "status_counts": dict(Counter(row[0] for row in samples)),
        "latency_ms": dict(zip(("p50", "p95", "p99"), latencies.round(3))),
        "fallbacks": fallbacks,
        "fallback_rate_among_http_200": round(fallbacks / len(successes), 4) if successes else None,
    }


async def run_benchmark(catalog, count, concurrency, scenario):
    model = SimulatedModel(SCENARIOS[scenario])
    work = (dict(payload, top_k=5) for payload in fixtures(count))
    results = {arm: [] for arm in ARM_NAMES.values()}
    with tempfile.TemporaryDirectory() as directory:
        async with httpx.AsyncClient(base_url="http://model/v1/", transport=httpx.MockTransport(model.respond)) as llm:
            app = create_app(catalog=catalog, client=llm,
                             event_db=Path(directory) / "benchmark.sqlite", enable_redis=False)
            async with app.router.lifespan_context(app):
                async with httpx.AsyncClient(base_url="http://benchmark", transport=httpx.ASGITransport(app=app)) as client:
                    async def worker():
                        for payload in work:
                            arm = ARM_NAMES[variant(payload["user_id"])]
                            start = perf_counter()
                            response = await client.post("/v1/recommend", json=payload)
                            elapsed = (perf_counter() - start) * 1000
                            fallback = response.json().get("fallback_triggered", False)
                            results[arm].append((response.status_code, elapsed, fallback))

                    start = perf_counter()
                    await asyncio.gather(*(worker() for _ in range(concurrency)))
                    elapsed = perf_counter() - start
                    metrics = (await client.get("/metrics")).raise_for_status().text
    reasons = {sample.labels["reason"]: int(sample.value)
               for family in text_string_to_metric_families(metrics)
               for sample in family.samples if sample.name == "memberai_fallbacks_total"}
    return {
        "scenario": scenario, "requests": count, "concurrency": concurrency,
        "request_budget_ms": 150, "spike_probability": model.spike_rate,
        "mock_calls": model.calls, "mock_spikes": model.spikes,
        "throughput_rps": round(count / elapsed, 2), "fallback_reasons": reasons,
        "arms": {arm: summarize(samples) for arm, samples in results.items()},
    }


async def run_all(args):
    catalog = TwoStageRecSysService(args.artifacts)
    scenarios = SCENARIOS if args.scenario == "all" else [args.scenario]
    return [await run_benchmark(catalog, args.requests, args.concurrency, name) for name in scenarios]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--requests", type=int, default=200)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--scenario", choices=["all", *SCENARIOS], default="all")
    args = parser.parse_args()
    if args.requests < 2 or args.concurrency < 1:
        parser.error("At least two requests and positive concurrency are required.")
    print(json.dumps(asyncio.run(run_all(args)), indent=2))


if __name__ == "__main__":
    main()
