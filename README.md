<p align="center">
  <img src="docs/assets/agrorag-logo.png" width="92" alt="AgroRAG logo" />
</p>
<h1 align="center">AgroRAG</h1>
<p align="center">Evidence-based AI for Brazilian cattle nutrition and pasture management.</p>
<p align="center">
  <img src="docs/assets/badges/python.png" alt="Python" height="23" />
  <img src="docs/assets/badges/docling.png" alt="Docling" height="23" />
  <img src="docs/assets/badges/openai.png" alt="OpenAI" height="23" />
  <img src="docs/assets/badges/bm25.png" alt="BM25" height="23" />
  <img src="docs/assets/badges/qdrant.png" alt="Qdrant" height="23" />
  <img src="docs/assets/badges/fastapi.png" alt="FastAPI" height="23" />
  <img src="docs/assets/badges/web.png" alt="HTML · CSS · JS" height="23" />
</p>
<p align="center">
  <img src="docs/assets/badges/mlflow.png" alt="MLflow" height="23" />
  <img src="docs/assets/badges/otel.png" alt="OpenTelemetry" height="23" />
  <img src="docs/assets/badges/prometheus.png" alt="Prometheus" height="23" />
  <img src="docs/assets/badges/tempo.png" alt="Tempo" height="23" />
  <img src="docs/assets/badges/grafana.png" alt="Grafana" height="23" />
</p>
<p align="center"><a href="README.pt-BR.md">Português</a> · English</p>

## Demo

![AgroRAG Demo](docs/assets/agrorag-demo.gif)

## How it works

![AgroRAG architecture](docs/assets/architecture-en.png)

- **Data:** PDFs processed with Docling and organized into 635 searchable chunks.
- **Retrieval:** vector search with Qdrant and keyword search with BM25.
- **Generation:** five relevant chunks are sent to the model, which returns an answer with citations.
- **Monitoring:** latency, token usage and query outcomes are tracked in Grafana.

## Experiments

The main goal was to find the retrieval configuration that best covers the evidence needed to answer a question.

| Experiment | What was tested |
|---|---|
| Chunking | Fixed, hierarchical and hybrid |
| Weighted RRF | 33 configurations |
| MMR | 14 configurations |
| Reranking | 6 configurations |
| Generation | Prompt refinement and top-5 vs. top-10 |

The selected configuration uses **30% vector search and 70% keyword search**. MMR and reranking were left out because they did not improve evidence recall in the tested settings. Top-5 also uses less context than top-10.

## Results

![Retrieval experiments and final TEST results](docs/assets/results-en.png)

| Final TEST (20 questions) | Result |
|---|---:|
| Strict pass rate | **90% (18/20)** |
| Evidence recall@5 | **94.44%** |
| Structural validity | 95% |
| Correct abstention | 2/2 |

The benchmark uses 40 DEV questions for experimentation and 20 held-out TEST questions for the final evaluation with an LLM judge. The small sample limits generalization. Mean retrieval latency in the local in-memory benchmark was 19.9 ms, excluding generation.

See the [experimental details](docs/experiments-en.md) for more metrics and decisions.

## Run locally

Requires a prepared runtime data export, a populated Qdrant collection, uv and an OpenAI API key set in the environment.

```bash
uv sync --locked
podman start agrorag-qdrant
uv run python -m agrorag.cli --check --root "$HOME/.local/share/agrorag/runtime-v1"
uv run uvicorn agrorag.web.app:create_web_app --factory --host 127.0.0.1 --port 8000
```

Open [the web app](http://localhost:8000) or [API docs](http://localhost:8000/docs).

- [Runtime setup and data export](CORE_RUNTIME.md)
- [Monitoring setup](OBSERVABILITY.md)

Research prototype for informational use, not individual veterinary advice.
