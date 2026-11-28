# MemberAI — Real-Time Recommendations and LLM Orchestration

A portfolio recommendation service that combines a two-stage recommender with an optional LLM reranker for in-session intent. MovieLens 1M supplies the offline training and evaluation data.

```mermaid
flowchart TD
    R["POST /v1/recommend"] --> F["Two-tower embeddings and FAISS"]
    F --> X["XGBoost ranker"]
    S["Redis session genre"] --> X
    X --> A["Stable user-level assignment"]
    A -->|Control| E["Log exposure and return"]
    A -->|Treatment with intent| L["LLM rerank within budget"]
    L -->|Validated permutation| E
    L -->|Timeout, bad output, or open circuit| E
```

## Run locally

Python 3.12 is the reference environment. Train with CPU, Apple Silicon MPS, or CUDA using a compatible PyTorch installation.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
# Linux CPU
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
# For Apple Silicon, use: python -m pip install torch
mkdir -p data
curl -fL https://files.grouplens.org/datasets/movielens/ml-1m.zip -o data/ml-1m.zip
unzip -q data/ml-1m.zip -d data
python -m memberai.train --epochs 5 --device cpu
# Use --device mps on Apple Silicon.
python -m pytest -q
python -m uvicorn app.api.main:app --host 127.0.0.1 --port 8000
```

After training, `docker compose up --build` runs the API with Redis 7 and Prometheus. It binds the API and Prometheus to loopback on ports 8000 and 9090. For a native API process, set `REDIS_URL=redis://127.0.0.1:6379/0` to use a local Redis service. Redis holds a click-derived genre for 30 minutes. The service continues with an empty session feature if Redis is unavailable.

```bash
curl -fsS http://127.0.0.1:8000/v1/recommend \
  -H 'Content-Type: application/json' \
  -d '{"request_id":"demo-1","user_id":42,"context_query":"a funny sci-fi movie","top_k":5,"latency_budget_ms":250}'
```

The online response includes the assigned arm, whether LLM fallback occurred, elapsed serving time, and ranked items. Cold-start users are retrieved using the normalized population-average embedding, then ranked with item popularity among the features. The existing `/v1/recommendations` endpoint retains its response schema. `/health` and `/healthz` both report service readiness once artifacts load.

Prometheus exposes `member_ai_recommend_latency_ms` for completed responses, `member_ai_ab_exposure_total` for unique persisted exposures, and `member_ai_llm_fallback_total` for persisted fallback responses. Replaying a request ID counts as another served response and reuses the original exposure.

Post `request_id`, `user_id`, and an exposed `item_id` to `/v1/events/click`. Exposure retries return the stored response for the same request. A changed payload with the same request ID returns HTTP 409. Clicks are attributed to the exact exposure and repeated click events count once. `python -m memberai.experiment events.sqlite` reports user counts, exposures, exposure CTR, and fallback counts by arm. CTR is descriptive. Live inference of treatment effect would require client impression instrumentation and analysis at the randomized user level.

### Deployment profiles

`docker compose up --build` starts the CPU stack. Set `MEMBERAI_ARTIFACTS=./artifacts/retrieval-only` when using the standalone training commands. API and Prometheus bind to localhost. Redis and the optional vLLM service remain on the Compose network. SQLite events use a persistent named volume.

On a Linux host with Docker configured for an NVIDIA GPU, enable the pinned vLLM profile:

```bash
LLM_BASE_URL=http://vllm:8000/v1 LLM_MODEL=memberai docker compose --profile gpu up --build
```

The GPU profile serves Qwen2.5-1.5B-Instruct under the alias `memberai`. The API can start while the model loads and uses the normal fallback during upstream errors. Both profile configurations were validated with Docker Compose. Runtime validation of the GPU container needs an NVIDIA host. See [vLLM's Docker deployment guide](https://docs.vllm.ai/en/stable/deployment/docker/).

### LLM serving

Point `LLM_BASE_URL` to a reachable OpenAI-compatible `/v1` base URL and set `LLM_MODEL` to the served model name. Set `LLM_API_KEY` if the endpoint requires it. For example, start a separately installed vLLM server on a GPU machine using:

```bash
vllm serve Qwen/Qwen2.5-1.5B-Instruct --served-model-name memberai --port 8001
LLM_BASE_URL=http://127.0.0.1:8001/v1 LLM_MODEL=memberai \
  python -m uvicorn app.api.main:app --host 127.0.0.1 --port 8000
```

Treatment sends the intent and up to 20 candidate records to the configured model endpoint. The service validates candidate IDs and reconstructs responses using catalog metadata. It accepts a complete permutation or a subset with short rationales, then fills open slots from Stage 2 in rank order. The circuit breaker opens after three consecutive failures, waits 15 seconds, and allows one recovery probe per service process. Calls that exhaust the core request budget return HTTP 504. The LLM sub-deadline reserves time for fallback and the exposure write.

The proof-of-concept serving boundary is a trusted local network. A public deployment needs identity from an authenticated gateway, rate limiting, event retention controls, and shared storage for multiple replicas. SQLite records recommendation responses as server-side exposures and persists hashed request fingerprints. The Redis feature write is best effort after durable click logging. Raw intents are sent only to the configured inference endpoint during treatment and are omitted from the event database.

## Train the retriever separately

```bash
python -m pipelines.train_two_tower --device cpu --epochs 5
# On an Apple Silicon Mac with MPS available:
python -m pipelines.train_two_tower --device mps --epochs 5
```

The standalone command writes `artifacts/retrieval-only/` by default. Each epoch reports Recall@20 and NDCG@10 on the middle timestamp window. The last timestamp window stays reserved for the final two-stage comparison. The standalone output includes embeddings, the FAISS index, catalog mappings, and `retrieval_epochs.json`. Use `python -m memberai.train` to also train XGBoost and generate the serving bundle in `artifacts/`.

## Train the stage-two ranker separately

```bash
python pipelines/train_ranker.py --artifacts artifacts/retrieval-only
```

This uses the existing FAISS candidates and trains on the middle timestamp window. Features include two-tower similarity, log user activity, log item popularity, historical genre affinity, genre count, and the Redis session-genre match. Historical affinity and activity come from the Stage-1 training history. The command writes `ranker.json` and `ranker_evaluation.json` beside the Stage-1 artifacts. Set `ARTIFACT_DIR=artifacts/retrieval-only` to serve this bundle.

The Milestone 2 held-out result was **0.186305 NDCG@10** for Stage 2 versus **0.140639** for Stage 1, an absolute gain of **0.045666**. The popularity baseline reached **0.196084**. See [Milestone 2 metrics](benchmarks/ranker-evaluation.json). The table below records the original three-feature ranker run.

## Benchmarks

The trainer uses one global timestamp split with 800,164 training ratings, 100,024 ranker-validation ratings, and 100,021 held-out test ratings. Ratings of at least four define relevance. Embeddings and popularity use the first window. XGBoost learns from candidates in the second window, including a genre feature derived from prior interactions. Test evaluation uses an empty session feature and measures 1,186 users with 54,334 held-out relevant items in the trained catalog. Users with no embedding receive popularity candidates. Unseen items outside the train catalog are excluded, so the metrics describe ranking within the eligible catalog.

| Offline method | Recall@10 | NDCG@10 |
| --- | ---: | ---: |
| Popularity | 0.0526 | **0.1961** |
| Two-tower + FAISS | 0.0374 | 0.1406 |
| Two-tower + FAISS + XGBoost | **0.0534** | 0.1845 |

XGBoost improved retrieval-only NDCG@10 by 31.2% relative. Popularity still placed relevant movies higher on average. The holdout evaluates non-LLM retrieval and ranking quality.

Replay runs the trained service through its ASGI API with an isolated event database. Default input is a synthetic 50/50 workload. Use `--input requests.jsonl` to replay sanitized request payloads with unique IDs. Each recorded scenario contains 400 requests at concurrency 8 with a 150 ms request budget. The default mock validates rerank wiring and failure handling. It gives no evidence about LLM recommendation quality or GPU throughput.

| Upstream behavior | Total requests/sec | Treatment p95 | Treatment p99 | HTTP 200 |
| --- | ---: | ---: | ---: | ---: |
| Valid mock output | 453.41 | 32.36 ms | 46.20 ms | 400/400 |
| Slow mock upstream | 489.31 | 45.76 ms | 113.66 ms | 400/400 |
| Malformed mock output | 545.91 | 21.34 ms | 38.34 ms | 400/400 |

```bash
python -m memberai.replay --mode valid
python -m memberai.replay --mode timeout
python -m memberai.replay --mode invalid
LLM_BASE_URL=http://127.0.0.1:8001/v1 LLM_MODEL=memberai python -m memberai.replay --mode real
```

See [benchmark JSON](benchmarks/) for per-arm metrics. A live local Redis 7.4.2 and Uvicorn smoke test verified the recommendation, attributed click, Redis TTL, and metrics paths. Replay ran on Linux x86-64 CPU. The vLLM example, Docker Compose stack, and Apple Silicon path require validation on their target environments.

For live p95 use `histogram_quantile(0.95, sum by (le, variant) (rate(memberai_recommend_seconds_bucket[5m])))` in Prometheus. Use `0.99` for p99. Fallbacks use `memberai_fallbacks_total` grouped by reason.

### Tail-latency benchmark

```bash
python -m pipelines.benchmark_ab_and_latency --artifacts artifacts/retrieval-only
```

The benchmark calls `POST /v1/recommend` using trained MovieLens artifacts, an isolated SQLite event database, and an in-process mock OpenAI-compatible endpoint. Each scenario sends 200 requests at concurrency 16, balanced across the two deterministic arms, with a 150 ms request budget. The mock returns in 45 ms when fast and waits 350 ms on an injected spike. Its fixed seed selects spikes. The benchmark reports latency across all responses, including HTTP errors. Fallback percentages use HTTP 200 treatment responses as their denominator.

| Scenario | Arm | p50 | p95 | p99 | HTTP 200 | Fallbacks |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Baseline | Control | 25.64 ms | 62.06 ms | 90.15 ms | 100/100 | 0 |
| Baseline | Treatment | 36.56 ms | 134.67 ms | 153.07 ms | 95/100 | 65/95 |
| 15% tail spikes | Control | 29.31 ms | 47.71 ms | 49.01 ms | 100/100 | 0 |
| 15% tail spikes | Treatment | 76.83 ms | 109.53 ms | 115.85 ms | 100/100 | 15/100 |
| Continuous spikes | Control | 25.50 ms | 102.33 ms | 118.55 ms | 100/100 | 0 |
| Continuous spikes | Treatment | 25.51 ms | 123.09 ms | 140.54 ms | 97/100 | 97/97 |

Total throughput was **352.84**, **263.02**, and **418.66 requests/s**, respectively, including failures. In the continuous-spike run, eight actual model attempts timed out and 89 completed requests skipped model calls because the circuit was open. The baseline and continuous-spike runs also returned 503s and 504s, indicating event-store and request-deadline failures under concurrent load. These are single-run Linux CPU measurements. The setup excludes Redis and uses ASGI transport, so the figures measure the application path with simulated upstream delay. See the [raw benchmark results](benchmarks/milestone-4-latency.json).

For the five-epoch CPU retrieval run, epoch 5 reached **0.086078 Recall@20** and **0.234855 NDCG@10** on validation. The held-out Stage-1 and Stage-2 NDCG@10 scores were **0.140639** and **0.186305**, respectively.

### Interview trade-offs

- Exact FAISS inner-product search is simple at MovieLens scale. Compare approximate index recall, latency, and memory when the catalog grows.
- XGBoost trains on the candidates that the first stage retrieves. It cannot recover relevant movies filtered out before ranking.
- Stable user assignment keeps repeat visits in the same arm, while deadline-aware degradation protects serving during LLM outages. Report results by assigned arm, including treatment requests that fell back.
- Use MovieLens under its included terms and download it directly from [GroupLens](https://grouplens.org/datasets/movielens/1m/).
