# AgroRAG API v1

This package adds a local HTTP service over the already tested AgroRAG Core
Engine. It does not modify the corpus, vector database, frozen prompt, retrieval
parameters, experimental evaluators or benchmark files.

## Fedora installation

Extract this code ZIP at the root of the existing AgroRAG Git project. Install
the API dependencies using the project's UV environment:

```bash
uv add fastapi uvicorn
uv add --dev httpx
uv run ruff check --fix src/agrorag/api tests/test_api.py
uv run ruff format src/agrorag/api tests/test_api.py
uv run ruff check .
uv run mypy src
uv run pytest -v
```

The development test client uses httpx. Some newer Starlette versions warn about
its deprecation; the offline tests worked with FastAPI 0.141.1 and httpx 0.28.1.

Set the environment variables in the server terminal:

```bash
export AGRO_RUNTIME_ROOT="$HOME/.local/share/agrorag/runtime-v1"
export AGRO_QDRANT_URL="http://localhost:6333"
if [ -z "${OPENAI_API_KEY:-}" ]; then
  read -rs -p "OpenAI API Key: " OPENAI_API_KEY
  echo
  export OPENAI_API_KEY
fi
uv run uvicorn agrorag.api.main:app --host 127.0.0.1 --port 8000 --workers 1
```

Qdrant must be running. The runtime verifies all vectors, payloads and point
identities at startup and owns provider clients until shutdown. Each successful
query uses one embedding request and one generation request. The server reuses
the initialized BM25 index. It does not rebuild Qdrant or call the LLM judge.

Use http://127.0.0.1:8000/docs for the Swagger UI (the browser may need internet
access to load Swagger's standard static assets).

## Endpoints

- GET /health: process liveness, no provider call.
- GET /ready: checks Qdrant collection existence and live point count. Startup
  verification was comprehensive; this cheap probe is not a repeated vector
  audit and does not test API key validity.
- GET /v1/config: public frozen config metadata, no prompt, no secret.
- POST /v1/query: accepts just {"question": "..."}; returns the Core Engine
  QueryResult, with source metadata, claims, citations, usage and timings.

Codes: 200 answered or insufficient_evidence, 422 invalid question/body, 429
one query already in flight, 502 upstream failure or invalid_response, 503
runtime not ready. Provider failures are not recast as evidence insufficiency.
The query worker holds a semaphore until its synchronous provider calls finish.

Logs include request ID, engine trace ID when available, status, token usage,
stage latency and config hash; no automatic question or answer text logging.
This is basic structured logging, not OpenTelemetry or MLflow production tracing.

## Smoke test

In a second terminal:

```bash
curl -sS http://127.0.0.1:8000/health
curl -sS http://127.0.0.1:8000/ready
curl -sS http://127.0.0.1:8000/v1/config
curl -sS -X POST http://127.0.0.1:8000/v1/query \
  -H 'Content-Type: application/json' \
  -d '{"question":"Quais práticas ajudam a conservar uma pastagem?"}'
```

The first three calls do not use OpenAI.

This version is intentionally local-only: no authentication, TLS, distributed
rate limit, request body byte limit, or cumulative budget guard yet. Do not bind
to 0.0.0.0 or expose to the internet. One worker, one paid query at a time. SDK
timeouts are set, but there is no whole-request deadline. Before deployment,
implement authentication, quotas, body limits, observability and load tests.
