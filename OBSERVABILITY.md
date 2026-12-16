# AgroRAG local observability V1

Adds optional instrumentation to the Core Engine (default no-op), a separate
observed FastAPI factory, real OTLP spans, Prometheus metrics and a provisioned
Grafana dashboard. No change to model, prompt, ranking, chunk files, benchmark,
Qdrant collections or existing uninstrumented API endpoints. Replaces only
`src/agrorag/core/engine.py` to add the optional stage observer.

## Install

Extract at the project root after committing any local changes to the engine.
Install the explicit runtime dependencies:

```bash
uv add opentelemetry-sdk opentelemetry-exporter-otlp-proto-http prometheus-client
uv run ruff check --fix src/agrorag/core/engine.py src/agrorag/observability tests/test_observability.py
uv run ruff format src/agrorag/core/engine.py src/agrorag/observability tests/test_observability.py
uv run ruff check .
uv run mypy src
uv run pytest -v
```

The end-to-end SDK test uses an in-memory OTel exporter, not the OpenAI API.
It skips if OTel/Prometheus are absent; after installing the three packages
expect the test to execute. Local package tests verified the engine hook, HTTP
status tracking, simulated error tracing and regression tests. Containers and
the installed SDK could not be tested in the delivery environment.

## Start infrastructure

```bash
bash infra/observability/start.sh
```

When first creating Grafana, enter a password of at least eight characters.
Login user is admin. The password is not committed; it is a local container
environment setting and may be visible to whoever controls Podman.

This creates named volumes and containers separate from Qdrant and MLflow.
Uses rootless Podman host networking so the containers can access the local
host's API, but binds service endpoints to loopback. Image versions are
specified; verify image pulls and running containers on Fedora. Never expose
these services externally. If a container name already exists, script starts
it instead of replacing it.

```bash
podman ps --filter name=agrorag
curl -fsS http://127.0.0.1:3200/ready
curl -fsS http://127.0.0.1:9090/-/ready
curl -fsS http://127.0.0.1:3000/api/health
```

Tempo may need time before readiness. For errors use `podman logs agrorag-tempo`
(or the prometheus/grafana container name). Don't delete the Qdrant container.

## Restart the API with tracing

Stop the old Uvicorn process (Ctrl+C). In the same terminal as your existing key:

```bash
export AGRO_RUNTIME_ROOT="$HOME/.local/share/agrorag/runtime-v1"
export AGRO_QDRANT_URL="http://127.0.0.1:6333"
export OTEL_EXPORTER_OTLP_TRACES_ENDPOINT="http://127.0.0.1:4318/v1/traces"
uv run uvicorn agrorag.observability.app:create_observed_app --factory --host 127.0.0.1 --port 8000 --workers 1
```

If the key is missing, import it using the existing read -rs method. Do not store
it in Git. Original uninstrumented API stays available for fallback.

Open the Swagger UI at /docs, check /ready, issue a single query. Observe:

- http://127.0.0.1:8000/metrics — Prometheus exposition
- http://127.0.0.1:9090/targets — scrape state (UP when API running)
- http://127.0.0.1:3000/d/agrorag-runtime-v1 — Grafana dashboard
- Grafana Explore → AgroRAG Tempo → search for service.name = agrorag.
  Alternatively copy the 32-character otel_trace_id from the server's rag_trace
  event into Tempo trace-ID search. The existing UUID trace_id remains unchanged.

Telemetry is batched and may arrive a few seconds later. Grafana p95 panels use
five-minute histogram windows, approximate percentiles, and need observations
and scrapes. One query is not a meaningful performance benchmark.

The root span rag.query and four stage spans measure actual execution, not
synthetic reconstructed timings. HTTP metrics count all POST /v1/query server
responses including validation and busy errors. Stage durations include failed
stages. Token counters only include usage reported in completed Core Engine
results; failures occurring after provider billing can incur uncounted tokens.
No raw questions, chunks, responses, prompts, keys or exception bodies are
included in these telemetry records. No full HTTP request-body instrumentation
or automatic SDK instrumentation. The old app trace UUID is recorded as a
correlation attribute, not used as an OpenTelemetry trace ID.
Metrics reset on API restart; the local Prometheus time series persist for
seven days, and Tempo retention is configured for seven days. The dashboard
is provisioned from Git-controlled JSON and is not an experiment metric log.
No MLflow runs or test dataset accesses in the live path.
No authentication on API/Tempo/Prometheus; only local use. Grafana is password
protected. This configuration is not intended for production exposure.

To stop monitoring containers without deleting volumes or affecting Qdrant:
```bash
bash infra/observability/stop.sh
```
