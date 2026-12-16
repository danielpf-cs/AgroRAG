# AgroRAG

[Português](README.pt-BR.md) · English

An AI-powered research assistant for Brazilian beef cattle nutrition and pasture management. Ask a technical question in Portuguese and get an answer backed by excerpts and page references from the document collection.

When the available evidence is insufficient, AgroRAG can abstain instead of guessing.

## Architecture

![AgroRAG architecture: document preparation, online query and evaluation](docs/assets/architecture-en.png)

The Core Engine retrieves the five best chunks, generates an answer with citations and validates its structure. The model can abstain when evidence is insufficient; invalid citations are rejected. Monitoring records latency, tokens, outcomes and traces without automatically logging question text.

## Experiments

### 1. Document processing and retrieval

PDFs were processed with Docling, retaining text, tables, document IDs and page references. Three chunking strategies were implemented:

| Strategy | Chunks |
|---|---:|
| Fixed | 369 |
| Hierarchical | 588 |
| Hybrid (selected) | 635 |

The selected hybrid configuration uses up to 512 tokens and 64-token overlap. It uses `text-embedding-3-small` (1,536 dimensions), cosine similarity and BM25.

### 2. Ranking optimization

Experiments used DEV (40 questions, 37 answerable). Retrieval metrics measure annotated evidence, not merely whether a relevant document appears.

| Experiment | Configurations |
|---|---:|
| Weighted RRF: 11 weights × 3 strategies | 33 |
| MMR: 7 λ values × 2 RRF weights | 14 |
| Cross-encoder: 3 depths × 2 RRF weights | 6 |

RRF and MMR sweeps reused previously retrieved candidates, with no new OpenAI or Qdrant calls. The `BAAI/bge-reranker-v2-m3` cross-encoder scored 2,000 unique question/chunk pairs on a Tesla T4.

| Hybrid configuration on DEV | Recall@5 | All evidence@5 | MRR@5 |
|---|---:|---:|---:|
| BM25 (100% keyword) | 82.43% | 81.08% | 0.7523 |
| **RRF 30/70** | **83.78%** | **81.08%** | 0.7099 |
| RRF + MMR (λ = 0.8) | 81.08% | 78.38% | 0.7023 |
| RRF + reranker (top-20) | 81.08% | 78.38% | 0.7523 |

![Effect of lambda on MMR](docs/assets/mmr-en.png)

**Decision:** prioritize evidence coverage and keep RRF 30/70. Some MMR settings tied the baseline. The cross-encoder improved MRR in this setting but lowered recall and full evidence coverage. Both were disabled.

### 3. Generation and answer evaluation

The `gpt-6-luna` generator answers from retrieved context only. Claims carry literal citations; an LLM judge (`gpt-6.1-terra`) assesses correctness, completeness, grounding and abstention.

In a six-question pilot, top-5 passed 5/6 and top-10 passed 4/6, including correct abstentions. The main issue was avoidable abstention despite sufficient context. Prompt V2 emphasized combining complementary evidence while retaining citation requirements.

| Prompt V2 (40 DEV questions) | Top-5 | Top-10 |
|---|---:|---:|
| Structural validity | 97.5% | 92.5% |
| Abstention | 15% | 15% |
| Total input tokens | 94,858 | 173,322 |

These are structure and usage measurements, not semantic quality scores. The frozen configuration uses top-5. MLflow tracks configurations, dataset hashes, models and results for traceability.

## Final results — TEST

![DEV retrieval comparison and held-out TEST results](docs/assets/results-en.png)

| Metric | Result |
|---|---:|
| Strict pass rate | **90% (18/20)** |
| Pass rate on answerable questions | 88.9% (16/18) |
| Correct abstention on unanswerable questions | 100% (2/2) |
| Evidence recall@5 | 94.44% |
| All evidence@5 | 94.44% |
| MRR@5 | 0.7083 |
| Structural validity | 95% |
| Mean retrieval latency | 19.94 ms |

TEST was held out for the final evaluation of a single frozen configuration. Of the two non-passing cases, one failed structural validation and one failed answer quality. One benchmark/context conflict was also recorded.

**Limitations:** TEST contains only 20 questions and uses automated judging. Latency measures retrieval with local in-memory Qdrant, not end-to-end response time. Citation validation is structural, not proof of semantic grounding. The local application passed 157 automated software tests, a separate measure from RAG quality.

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
