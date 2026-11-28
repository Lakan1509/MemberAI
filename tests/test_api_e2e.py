import json

from fastapi.testclient import TestClient
import httpx
import pytest

from app.ab_testing.router import variant
from app.api.main import create_app
from memberai.replay import make_stub


class FakeRecSys:
    def recommend(self, user, genre, k):
        return [{"item_id": i, "title": f"Movie {i}", "genres": ["Comedy"], "score": .8}
                for i in range(1, 5)]


@pytest.mark.parametrize(("arm", "mode", "expected_ids", "fallback"), [
    ("control", "timeout", [1, 2], False),
    ("treatment", "valid", [4, 3], False),
    ("treatment", "timeout", [1, 2], True),
    ("treatment", "invalid", [1, 2], True),
])
def test_online_recommend(tmp_path, monkeypatch, arm, mode, expected_ids, fallback):
    monkeypatch.setenv("EVENT_DB", str(tmp_path / "events.sqlite"))
    monkeypatch.delenv("REDIS_URL", raising=False)
    user = next(i for i in range(1, 100) if variant(i) == arm)
    payload = {"request_id": "online", "user_id": user, "context_query": "comedy",
               "top_k": 2, "latency_budget_ms": 200}
    with TestClient(create_app(catalog=FakeRecSys(), client=make_stub(mode))) as client:
        assert client.get("/health").json() == {"status": "ok"}
        response = client.post("/v1/recommend", json=payload)
        assert response.status_code == 200
        body = response.json()
        assert body["variant"] == ("control_recsys" if arm == "control" else "treatment_llm_orchestrated")
        assert body["fallback_triggered"] is fallback
        assert body["user_id"] == user
        assert [item["item_id"] for item in body["items"]] == expected_ids
        assert client.post("/v1/recommend", json=payload).status_code == 200
        metrics = client.get("/metrics").text
        assert f'member_ai_ab_exposure_total{{experiment_id="llm_rerank_v1",variant="{body["variant"]}"}} 1.0' in metrics
        assert "member_ai_recommend_latency_ms_bucket" in metrics
        assert ("member_ai_llm_fallback_total{experiment_id=" in metrics) is fallback


def test_online_rationale_and_legacy_response(tmp_path, monkeypatch):
    monkeypatch.setenv("EVENT_DB", str(tmp_path / "events.sqlite"))
    monkeypatch.delenv("REDIS_URL", raising=False)

    def upstream(request):
        payload = {"ranked_items": [{"item_id": 4, "rationale": "Matches the comedy request."}]}
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(payload)}}]})

    model = httpx.AsyncClient(base_url="http://model/v1/", transport=httpx.MockTransport(upstream))
    user = next(i for i in range(1, 100) if variant(i) == "treatment")
    payload = {"request_id": "explanation", "user_id": user, "context_query": "comedy", "top_k": 2}
    with TestClient(create_app(FakeRecSys(), model)) as client:
        online = client.post("/v1/recommend", json=payload).json()
        assert [item["item_id"] for item in online["items"]] == [4, 1]
        assert online["items"][0]["rationale"] == "Matches the comedy request."
        legacy = client.post("/v1/recommendations", json=payload).json()
        assert "rationale" not in legacy["items"][0]
