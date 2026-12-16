"""Load frozen AgroRAG vectors into verified, independent Qdrant collections."""

from __future__ import annotations

import argparse
import importlib
import json
import math
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agrorag.retrieval.chunking_engine import ENCODING, STRATEGIES, VERSION, compact, digest, sha
from agrorag.retrieval.embedding_engine import DIMENSIONS, EMBED_VERSION, MODEL, verify_vector

INDEX_VERSION = "qdrant-v1"


@dataclass(frozen=True)
class Point:
    point_id: str
    vector: list[float]
    payload: dict[str, Any]


def load_rows(path: Path, checksum: str) -> list[dict[str, Any]]:
    raw = path.read_bytes()
    if sha(raw) != checksum:
        raise ValueError(f"File checksum mismatch: {path}")
    return [json.loads(line) for line in raw.splitlines() if line.strip()]


def collection_name(strategy: str, chunk_hash: str, vector_hash: str) -> str:
    fingerprint = digest(
        compact(
            {
                "version": INDEX_VERSION,
                "model": MODEL,
                "dimensions": DIMENSIONS,
                "distance": "cosine",
                "chunk_sha256": chunk_hash,
                "vector_sha256": vector_hash,
            }
        )
    )
    return f"agrorag_{strategy}_{fingerprint[:20]}"


def join_points(
    chunks: list[dict[str, Any]],
    vectors: list[dict[str, Any]],
    *,
    strategy: str,
    corpus_hash: str,
    chunk_hash: str,
    vector_hash: str,
    dimensions: int = DIMENSIONS,
) -> list[Point]:
    by_id = {v["chunk_id"]: v for v in vectors}
    chunk_ids = {c["chunk_id"] for c in chunks}
    if (
        len(by_id) != len(vectors)
        or len(chunk_ids) != len(chunks)
        or chunk_ids != set(by_id)
        or not chunks
    ):
        raise ValueError("Chunk/vector identity mismatch")
    name = collection_name(strategy, chunk_hash, vector_hash)
    points = []
    for chunk in chunks:
        cid = chunk["chunk_id"]
        row = by_id[cid]
        if (
            digest(chunk["text"]) != row["text_sha256"]
            or chunk["chunking_strategy"] != strategy
            or not chunk["evidence_ids"]
        ):
            raise ValueError(f"Invalid point content: {cid}")
        verify_vector(row["embedding"], dimensions)
        payload = {
            **chunk,
            "corpus_sha256": corpus_hash,
            "embedding_model": MODEL,
            "embedding_dimensions": dimensions,
            "text_sha256": row["text_sha256"],
            "chunk_file_sha256": chunk_hash,
            "vector_file_sha256": vector_hash,
        }
        point_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{name}:{cid}"))
        points.append(Point(point_id, row["embedding"], payload))
    return points


def load_strategy(
    root: Path, strategy: str, max_tokens: int, overlap: int
) -> tuple[list[Point], dict[str, Any]]:
    benchmark = json.loads(
        (root / "evaluation/benchmark_v1/manifest.json").read_text(encoding="utf-8")
    )
    chunk_dir = (
        root / "retrieval/chunks" / (f"{VERSION}-{strategy}-{ENCODING}-{max_tokens}-{overlap}")
    )
    vector_dir = (
        root
        / "retrieval/embeddings"
        / (f"{EMBED_VERSION}-{strategy}-{MODEL}-{DIMENSIONS}-{max_tokens}-{overlap}")
    )
    cm = json.loads((chunk_dir / "manifest.json").read_text(encoding="utf-8"))
    vm = json.loads((vector_dir / "manifest.json").read_text(encoding="utf-8"))
    common = {
        "corpus_sha256": benchmark["corpus_sha256"],
        "catalog_sha256": benchmark["catalog_sha256"],
        "strategy": strategy,
        "max_tokens": max_tokens,
        "overlap": overlap,
    }
    if (
        any(cm.get(k) != v or vm.get(k) != v for k, v in common.items())
        or cm["version"] != VERSION
        or cm["encoding"] != ENCODING
        or vm["version"] != EMBED_VERSION
        or vm["model"] != MODEL
        or vm["dimensions"] != DIMENSIONS
        or vm["chunk_sha256"] != cm["sha256"]
    ):
        raise ValueError(f"Manifest mismatch: {strategy}")
    chunks = load_rows(chunk_dir / "chunks.jsonl", cm["sha256"])
    vectors = load_rows(vector_dir / "vectors.jsonl", vm["vector_sha256"])
    if len(chunks) != cm["chunks"] or len(vectors) != vm["vectors"]:
        raise ValueError(f"Manifest counts mismatch: {strategy}")
    points = join_points(
        chunks,
        vectors,
        strategy=strategy,
        corpus_hash=common["corpus_sha256"],
        chunk_hash=cm["sha256"],
        vector_hash=vm["vector_sha256"],
    )
    manifest = {
        **common,
        "version": INDEX_VERSION,
        "collection": collection_name(strategy, cm["sha256"], vm["vector_sha256"]),
        "model": MODEL,
        "dimensions": DIMENSIONS,
        "distance": "cosine",
        "chunk_sha256": cm["sha256"],
        "vector_sha256": vm["vector_sha256"],
        "points": len(points),
        "point_ids_sha256": digest(compact(sorted(point.point_id for point in points))),
    }
    return points, manifest


def cosine(a: list[float], b: list[float]) -> float:
    if len(a) != len(b):
        raise ValueError("Vector dimension mismatch")
    dot = math.fsum(x * y for x, y in zip(a, b, strict=True))
    norm = math.sqrt(math.fsum(x * x for x in a) * math.fsum(y * y for y in b))
    if not norm:
        raise ValueError("Zero vector")
    return dot / norm


def index_points(
    client: Any, name: str, points: list[Point], dimensions: int, *, batch_size: int = 64
) -> float:
    if batch_size < 1 or not points:
        raise ValueError("Invalid indexing input")
    models = importlib.import_module("qdrant_client.models")
    if not client.collection_exists(name):
        client.create_collection(
            collection_name=name,
            vectors_config=models.VectorParams(size=dimensions, distance=models.Distance.COSINE),
        )
    config = client.get_collection(name).config.params.vectors
    if (
        not isinstance(config, models.VectorParams)
        or config.size != dimensions
        or config.distance != models.Distance.COSINE
    ):
        raise ValueError(f"Collection vector configuration mismatch: {name}")
    if client.count(collection_name=name, exact=True).count > len(points):
        raise ValueError(f"Unexpected extra points in collection: {name}")
    for start in range(0, len(points), batch_size):
        group = points[start : start + batch_size]
        client.upsert(
            collection_name=name,
            wait=True,
            points=[
                models.PointStruct(id=p.point_id, vector=p.vector, payload=p.payload) for p in group
            ],
        )
    if client.count(collection_name=name, exact=True).count != len(points):
        raise ValueError(f"Collection point count mismatch: {name}")
    # Verify all payloads and that stored vectors preserve cosine direction.
    for start in range(0, len(points), batch_size):
        group = points[start : start + batch_size]
        records = client.retrieve(
            collection_name=name,
            ids=[p.point_id for p in group],
            with_payload=True,
            with_vectors=True,
        )
        stored = {str(r.id): r for r in records}
        if set(stored) != {p.point_id for p in group}:
            raise ValueError(f"Stored ID mismatch: {name}")
        for p in group:
            r = stored[p.point_id]
            if (
                r.payload != p.payload
                or not isinstance(r.vector, list)
                or cosine(p.vector, r.vector) < 1.0 - 1e-5
            ):
                raise ValueError(f"Stored payload/vector mismatch: {p.point_id}")
    found = client.query_points(
        collection_name=name,
        query=points[0].vector,
        limit=1,
        with_payload=False,
        with_vectors=False,
    ).points
    if not found or found[0].score < 0.999:
        raise ValueError(f"Self-query smoke test failed: {name}")
    return float(found[0].score)


def write_manifest(root: Path, manifest: dict[str, Any]) -> None:
    folder = root / "retrieval/indexes"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{manifest['collection']}.json"
    payload = compact(manifest) + "\n"
    if path.exists():
        if path.read_text(encoding="utf-8") != payload:
            raise ValueError(f"Index manifest conflict: {path}")
        return
    temporary = path.with_suffix(".tmp")
    temporary.write_text(payload, encoding="utf-8")
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--db-path", type=Path, default=Path("/content/agrorag_qdrant"))
    parser.add_argument("--strategy", choices=(*STRATEGIES, "all"), default="all")
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--overlap", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    strategies = STRATEGIES if args.strategy == "all" else (args.strategy,)
    client = None
    try:
        if not args.plan_only:
            qdrant = importlib.import_module("qdrant_client")
            client = qdrant.QdrantClient(path=str(args.db_path))
        for strategy in strategies:
            points, manifest = load_strategy(args.root, strategy, args.max_tokens, args.overlap)
            if client is not None:
                score = index_points(
                    client,
                    manifest["collection"],
                    points,
                    DIMENSIONS,
                    batch_size=args.batch_size,
                )
                write_manifest(args.root, manifest)
                print(f"Self-query cosine: {score:.6f}")
                print("All points, payloads and vector directions verified.")
            print(json.dumps(manifest, indent=2))
    finally:
        if client is not None:
            client.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
