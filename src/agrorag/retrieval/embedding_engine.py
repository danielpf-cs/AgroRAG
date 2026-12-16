"""Generate versioned embeddings with content-addressed, resumable batch caches."""

from __future__ import annotations

import argparse
import importlib
import json
import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agrorag.retrieval.chunking_engine import ENCODING, STRATEGIES, VERSION, compact, digest, sha

EMBED_VERSION = "embedding-v1"
MODEL = "text-embedding-3-small"
DIMENSIONS = 1536


@dataclass(frozen=True)
class Input:
    key: str
    text: str
    tokens: int


@dataclass(frozen=True)
class BatchResult:
    vectors: list[list[float]]
    prompt_tokens: int
    response_model: str


Backend = Callable[[list[str]], BatchResult]


def write_once(path: Path, payload: str) -> None:
    if path.exists():
        if path.read_text(encoding="utf-8") != payload:
            raise ValueError(f"Refusing to overwrite existing data: {path}")
        return
    temporary = path.with_suffix(".tmp")
    temporary.write_text(payload, encoding="utf-8")
    temporary.replace(path)


def verify_vector(vector: list[float], dimensions: int) -> None:
    if (
        len(vector) != dimensions
        or any(not isinstance(x, (int, float)) or not math.isfinite(x) for x in vector)
        or not any(vector)
    ):
        raise ValueError("Invalid embedding vector")


def load_chunks(
    root: Path, strategies: tuple[str, ...], max_tokens: int, overlap: int
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, dict[str, Any]], dict[str, Input]]:
    benchmark = json.loads(
        (root / "evaluation/benchmark_v1/manifest.json").read_text(encoding="utf-8")
    )
    encoder = importlib.import_module("tiktoken").get_encoding(ENCODING)
    inputs: dict[str, Input] = {}
    chunks: dict[str, list[dict[str, Any]]] = {}
    manifests: dict[str, dict[str, Any]] = {}
    for strategy in strategies:
        path = (
            root / "retrieval/chunks" / (f"{VERSION}-{strategy}-{ENCODING}-{max_tokens}-{overlap}")
        )
        manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
        raw = (path / "chunks.jsonl").read_bytes()
        expected = {
            "corpus_sha256": benchmark["corpus_sha256"],
            "catalog_sha256": benchmark["catalog_sha256"],
            "version": VERSION,
            "strategy": strategy,
            "encoding": ENCODING,
            "max_tokens": max_tokens,
            "overlap": overlap,
            "sha256": sha(raw),
        }
        if any(manifest.get(key) != value for key, value in expected.items()):
            raise ValueError(f"Chunk manifest mismatch: {path}")
        rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
        if len(rows) != manifest["chunks"] or not rows:
            raise ValueError(f"Chunk count mismatch: {path}")
        seen: set[str] = set()
        for row in rows:
            chunk_id = row["chunk_id"]
            text = row["text"]
            tokens = len(encoder.encode(text, disallowed_special=()))
            if (
                chunk_id in seen
                or row["chunking_strategy"] != strategy
                or not text.strip()
                or tokens != row["token_count"]
                or not 0 < tokens <= min(max_tokens, 8192)
                or not row["evidence_ids"]
            ):
                raise ValueError(f"Invalid input chunk: {chunk_id}")
            seen.add(chunk_id)
            key = digest(text)
            if key in inputs and inputs[key].text != text:
                raise ValueError("Content digest collision")
            inputs[key] = Input(key, text, tokens)
        chunks[strategy] = rows
        manifests[strategy] = manifest
    return chunks, manifests, inputs


def read_cache(
    cache: Path, corpus_hash: str, dimensions: int = DIMENSIONS
) -> tuple[dict[str, list[float]], int]:
    vectors: dict[str, list[float]] = {}
    total_tokens = 0
    for path in sorted(cache.glob("batch-*.json")):
        batch = json.loads(path.read_text(encoding="utf-8"))
        if (
            batch["version"] != EMBED_VERSION
            or batch["corpus_sha256"] != corpus_hash
            or batch["model"] != MODEL
            or batch["response_model"] != MODEL
            or batch["dimensions"] != dimensions
        ):
            raise ValueError(f"Incompatible cache: {path}")
        records = batch["records"]
        if path.name != f"batch-{digest(compact(sorted(r['key'] for r in records)))}.json":
            raise ValueError(f"Cache batch identity mismatch: {path}")
        if batch["records_sha256"] != digest(compact(records)):
            raise ValueError(f"Cache record checksum mismatch: {path}")
        for row in records:
            key = row["key"]
            if key in vectors:
                raise ValueError(f"Repeated cache key: {key}")
            verify_vector(row["embedding"], dimensions)
            vectors[key] = row["embedding"]
        tokens = batch["prompt_tokens"]
        if not isinstance(tokens, int) or tokens < 0:
            raise ValueError(f"Invalid prompt token count: {path}")
        total_tokens += tokens
    return vectors, total_tokens


def batches(items: list[Input], batch_size: int, token_limit: int = 50000) -> list[list[Input]]:
    if not 1 <= batch_size <= 2048 or token_limit < 1:
        raise ValueError("Invalid batch configuration")
    output: list[list[Input]] = []
    current: list[Input] = []
    tokens = 0
    for item in items:
        if not 0 < item.tokens <= token_limit:
            raise ValueError("Input exceeds batch token limit")
        if current and (len(current) >= batch_size or tokens + item.tokens > token_limit):
            output.append(current)
            current = []
            tokens = 0
        current.append(item)
        tokens += item.tokens
    if current:
        output.append(current)
    return output


def make_backend() -> Backend:
    client = importlib.import_module("openai").OpenAI(max_retries=2, timeout=90.0)

    def embed(texts: list[str]) -> BatchResult:
        response = client.embeddings.create(
            model=MODEL,
            dimensions=DIMENSIONS,
            encoding_format="float",
            input=texts,
        )
        data = sorted(response.data, key=lambda row: row.index)
        if [row.index for row in data] != list(range(len(texts))):
            raise ValueError("API response index mismatch")
        return BatchResult(
            [row.embedding for row in data],
            response.usage.prompt_tokens,
            response.model,
        )

    return embed


def generate(
    inputs: dict[str, Input],
    cache: Path,
    corpus_hash: str,
    backend: Backend,
    *,
    batch_size: int = 64,
    max_batches: int | None = None,
    dimensions: int = DIMENSIONS,
) -> tuple[dict[str, list[float]], int]:
    if max_batches is not None and max_batches < 1:
        raise ValueError("max_batches must be positive")
    cache.mkdir(parents=True, exist_ok=True)
    vectors, _ = read_cache(cache, corpus_hash, dimensions)
    pending = [inputs[k] for k in sorted(inputs) if k not in vectors]
    queue = batches(pending, batch_size)
    calls = 0
    new_tokens = 0
    for i, group in enumerate(queue, 1):
        if max_batches is not None and calls >= max_batches:
            break
        start = time.perf_counter()
        result = backend([item.text for item in group])
        if len(result.vectors) != len(group) or result.response_model != MODEL:
            raise ValueError("API response model/count mismatch")
        if result.prompt_tokens < 0:
            raise ValueError("Invalid usage")
        records = []
        for item, vector in zip(group, result.vectors, strict=True):
            verify_vector(vector, dimensions)
            records.append({"key": item.key, "embedding": vector})
        batch_id = digest(compact(sorted(item.key for item in group)))
        payload = {
            "version": EMBED_VERSION,
            "corpus_sha256": corpus_hash,
            "model": MODEL,
            "response_model": result.response_model,
            "dimensions": dimensions,
            "prompt_tokens": result.prompt_tokens,
            "elapsed_seconds": time.perf_counter() - start,
            "records": records,
            "records_sha256": digest(compact(records)),
        }
        write_once(cache / f"batch-{batch_id}.json", compact(payload) + "\n")
        vectors.update(
            (item.key, vector) for item, vector in zip(group, result.vectors, strict=True)
        )
        new_tokens += result.prompt_tokens
        calls += 1
        print(f"Batch {i}/{len(queue)}: cached {len(group)} inputs", flush=True)
    return vectors, new_tokens


def export(
    root: Path,
    chunks: dict[str, list[dict[str, Any]]],
    manifests: dict[str, dict[str, Any]],
    vectors: dict[str, list[float]],
    cache: Path,
    dimensions: int = DIMENSIONS,
) -> None:
    for strategy, rows in chunks.items():
        input_manifest = manifests[strategy]
        out = (
            root
            / "retrieval/embeddings"
            / (
                f"{EMBED_VERSION}-{strategy}-{MODEL}-{dimensions}-"
                f"{input_manifest['max_tokens']}-{input_manifest['overlap']}"
            )
        )
        out.mkdir(parents=True, exist_ok=True)
        payload = "".join(
            compact(
                {
                    "chunk_id": row["chunk_id"],
                    "text_sha256": digest(row["text"]),
                    "embedding": vectors[digest(row["text"])],
                }
            )
            + "\n"
            for row in rows
        )
        write_once(out / "vectors.jsonl", payload)
        manifest = {
            "version": EMBED_VERSION,
            "strategy": strategy,
            "model": MODEL,
            "dimensions": dimensions,
            "corpus_sha256": input_manifest["corpus_sha256"],
            "catalog_sha256": input_manifest["catalog_sha256"],
            "chunk_sha256": input_manifest["sha256"],
            "vector_sha256": digest(payload),
            "vectors": len(rows),
            "unique_texts": len({digest(row["text"]) for row in rows}),
            "chunk_tokens": sum(row["token_count"] for row in rows),
            "max_tokens": input_manifest["max_tokens"],
            "overlap": input_manifest["overlap"],
            "cache_path": cache.relative_to(root).as_posix(),
        }
        write_once(out / "manifest.json", compact(manifest) + "\n")
        print(json.dumps(manifest, indent=2))
        print(f"Output: {out}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--strategy", choices=(*STRATEGIES, "all"), default="all")
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--overlap", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-batches", type=int)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    strategies = STRATEGIES if args.strategy == "all" else (args.strategy,)
    chunks, manifests, inputs = load_chunks(args.root, strategies, args.max_tokens, args.overlap)
    corpus_hash = next(iter(manifests.values()))["corpus_sha256"]
    cache = (
        args.root
        / "retrieval/embedding_cache"
        / (f"{EMBED_VERSION}-{MODEL}-{DIMENSIONS}-{corpus_hash}")
    )
    existing, cached_tokens = read_cache(cache, corpus_hash)
    pending = [inputs[k] for k in sorted(inputs) if k not in existing]
    print(
        json.dumps(
            {
                "model": MODEL,
                "dimensions": DIMENSIONS,
                "chunks": sum(map(len, chunks.values())),
                "unique_texts": len(inputs),
                "cached_texts": len(inputs) - len(pending),
                "pending_texts": len(pending),
                "pending_tokens": sum(item.tokens for item in pending),
                "planned_batches": len(batches(pending, args.batch_size)),
                "cache_prompt_tokens_total": cached_tokens,
            },
            indent=2,
        )
    )
    if args.plan_only:
        return 0
    vectors, tokens = generate(
        inputs,
        cache,
        corpus_hash,
        make_backend(),
        batch_size=args.batch_size,
        max_batches=args.max_batches,
    )
    remaining = set(inputs) - set(vectors)
    print(f"New API prompt tokens: {tokens}")
    print(f"Remaining inputs: {len(remaining)}")
    if not remaining:
        export(args.root, chunks, manifests, vectors, cache)
        return 0
    print("Partial run saved; rerun the same command to resume.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
