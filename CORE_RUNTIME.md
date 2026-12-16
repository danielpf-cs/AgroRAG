# AgroRAG Core Runtime V1

## What is included

- `src/agrorag/core/`: frozen configuration, schemas, orchestration and adapters.
- `src/agrorag/cli.py`: local entry point.
- `scripts/export_runtime_v1.py`: export only the necessary runtime artifacts.
- `tests/test_core_engine.py`: offline tests.

Use with the existing AgroRAG repository at the final TEST stage. Its prior
retrieval and generation modules must already be present. No new dependencies
are required beyond the existing OpenAI, Qdrant client and Pydantic dependencies.

The engine calls existing BM25, exact dense ranking, weighted RRF and structural
citation validation. It runs synchronous SDK calls in a worker thread for the
async interface; the CLI owns and closes the two clients. Service lifecycle and
concurrency limits will be implemented when exposing HTTP. There is no automatic
retry or fallback to another model. The exact prompt is loaded from the verified
frozen config, not a module global.

## Export (Colab)

After pushing the added Python modules and export script to GitHub, mount Drive,
clone or update the repository, and run:

```python
!PYTHONPATH=/content/AgroRAG/src python /content/AgroRAG/scripts/export_runtime_v1.py --root /content/drive/MyDrive/AgroRAG --output /content/agro_runtime_data_v1.zip
from google.colab import files
files.download("/content/agro_runtime_data_v1.zip")
```

The script refuses to overwrite an existing output. Export contains the frozen
configuration (including prompt and aggregate DEV results), benchmark metadata
manifest (only metadata, no questions or answers), hybrid chunk file,
vector file and associated manifests. Keep the data ZIP private; do not commit
it. No API calls, no evaluation runs and no Qdrant changes.

## Local use (Fedora)

```bash
cd ~/projetos/AgroRAG
ROOT="$HOME/.local/share/agrorag/runtime-v1"
mkdir -p "$ROOT"
unzip -n ~/Downloads/agro_runtime_data_v1.zip -d "$ROOT"
uv run python -m agrorag.cli --root "$ROOT" --check
```

The check verifies the configuration, source hashes, all 635 Qdrant payloads,
point IDs and vector directions against the existing local collection. It does
not create, update or delete collections or call OpenAI. The service must
already be listening on localhost:6333.

```bash
read -rs -p "OpenAI API Key: " OPENAI_API_KEY
export OPENAI_API_KEY
echo
uv run python -m agrorag.cli --root "$ROOT" --question "Quais fatores influenciam a capacidade de suporte de uma pastagem?"
```

One embedding request and one generation request per successful query, unless
a previous step fails. Query result contains structured claims and citations,
retrieved source metadata, trace ID, token counts and stage timings. It doesn't
log users' questions or responses automatically, and does not create MLflow
evaluation runs. The `--check` operation checks the collection, not API access.

Invalid citation structure suppresses all claims and returns invalid_response
(exit 2). Runtime errors (exit 1) are distinct from evidence insufficiency
(exit 0). Structural validation checks literal quote and chunk membership, not
semantic entailment. The benchmark's 90% strict pass rate was obtained on a
20-question synthetic held-out set with automatic judging and an in-memory
Qdrant backend, not on the local HTTP service or arbitrary new queries.
