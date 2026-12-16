# AgroRAG

[Português](README.pt-BR.md) · English

An AI-powered research assistant for Brazilian beef cattle nutrition and pasture management. Ask a technical question in Portuguese and get an answer backed by excerpts and page references from the document collection.

When the available evidence is insufficient, AgroRAG can abstain instead of guessing.

## How it works

```mermaid
flowchart LR
    A[Question] --> B[OpenAI embeddings]
    A --> C[BM25]
    B --> D[Qdrant]
    D --> E[Weighted RRF]
    C --> E
    E --> F[Top 5 chunks]
    F --> G[LLM]
    G --> H[Citation checks]
    H --> I[Answer or abstention]
```

The document pipeline extracts text and tables from PDFs, splits them into chunks and indexes them for search (635 chunks in V1). The selected configuration uses **30% vector search + 70% keyword search** with weighted reciprocal rank fusion (RRF).

## Results

![DEV retrieval comparison and held-out TEST results](docs/assets/results-en.png)

- **90% strict pass rate:** 16 successful answers and 2 correct abstentions out of 20 TEST questions.
- **94.4% evidence recall@5:** retrieval of annotated evidence across 18 answerable TEST questions.
- **19.9 ms** mean retrieval latency in the local in-memory TEST benchmark.
- **157 automated software tests** passed locally.

We compared chunking, dense and sparse search, weighted RRF, MMR and cross-encoder reranking on DEV (40 questions). The selected version uses neither MMR nor reranking: neither improved evidence recall in the tested settings (some MMR settings tied the baseline). TEST was evaluated with one frozen configuration and an LLM judge. Its small sample is a limitation, not a guarantee of real-world accuracy.

## Tech stack

**RAG:** Docling · Python · BM25 · Qdrant · OpenAI  
**Application:** FastAPI · HTML/CSS/JavaScript · optional LangGraph integration  
**Evaluation & monitoring:** MLflow · OpenTelemetry · Prometheus · Tempo · Grafana

## Run locally

Requires Python, uv, an OpenAI API key, the exported runtime data and a populated Qdrant collection. A fresh clone alone does not include the runtime data or build the index.

```bash
uv sync
# Existing local Qdrant container
podman start agrorag-qdrant

export AGRO_RUNTIME_ROOT="$HOME/.local/share/agrorag/runtime-v1"
export AGRO_QDRANT_URL="http://127.0.0.1:6333"
read -rs -p "OpenAI API key: " OPENAI_API_KEY; echo
export OPENAI_API_KEY

uv run python -m agrorag.cli --root "$AGRO_RUNTIME_ROOT" --check
uv run uvicorn agrorag.web.app:create_web_app --factory --host 127.0.0.1 --port 8000
```

Open [the web app](http://localhost:8000) or [API docs](http://localhost:8000/docs). For the optional monitoring stack, run `bash infra/observability/start.sh` and set `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT=http://127.0.0.1:4318/v1/traces` before starting the API.

```bash
uv run pytest -q
```

AgroRAG is a local research prototype, not a substitute for individual veterinary or technical advice.
