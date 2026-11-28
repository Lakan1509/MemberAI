import asyncio
import json

import httpx
import pytest

from app.ab_testing.router import log_exposure, variant
from app.orchestrator.llm_reranker import Circuit, rerank


def test_stable_balanced_assignment_and_exposure(caplog):
    first = [variant(user) for user in range(1, 1001)]
    assert first == [variant(user) for user in range(1, 1001)]
    assert 440 <= first.count("treatment") <= 560
    with caplog.at_level("INFO", logger="app.ab_testing.router"):
        log_exposure("example", 41, "treatment")
    assert json.loads(caplog.records[-1].message)["variant"] == "treatment_llm_orchestrated"


@pytest.mark.parametrize(("content", "reason"), [
    ("{not JSON", "invalid_output"),
    ('{"item_ids":[1,99]}', "invalid_output"),
    ('{"item_ids":[1,1]}', "invalid_output"),
    (None, "timeout"),
])
def test_bad_upstream_falls_back_and_opens_circuit(content, reason):
    async def exercise():
        candidates = [{"item_id": 1, "title": "A"}, {"item_id": 2, "title": "B"}]
        circuit = Circuit(threshold=2)
        calls = 0

        async def respond(request):
            nonlocal calls
            calls += 1
            assert request.url.path == "/v1/chat/completions"
            if content is None:
                await asyncio.sleep(10)
            return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

        async with httpx.AsyncClient(base_url="http://local/v1/", transport=httpx.MockTransport(respond)) as client:
            for expected in (reason, reason, "circuit_open"):
                deadline = asyncio.get_running_loop().time() + 0.05
                items, fallback = await rerank(client, "model", circuit, candidates, "intent", deadline, 0)
                assert items == candidates
                assert fallback == expected
        assert calls == 2

    asyncio.run(exercise())
