"""Evaluate rank-level fusion of dense Qdrant search and BM25 on frozen DEV."""

from __future__ import annotations

import argparse
import importlib
import json
import math
from collections import defaultdict
from contextlib import closing
from pathlib import Path
from statistics import mean
from time import perf_counter
from typing import Any

from agrorag.retrieval.chunking_engine import STRATEGIES, compact, digest, read
from agrorag.retrieval.dense_evaluator import KS, Support, load_dev, metrics, relevant, supported
from agrorag.retrieval.embedding_engine import DIMENSIONS, MODEL, verify_vector, write_once
from agrorag.retrieval.qdrant_indexer import load_strategy
from agrorag.retrieval.sparse_evaluator import K1, TOKENIZER, B, BM25Index, load_chunks

VERSION = "rrf-eval-v1"
RANK_CONSTANT = 60
CANDIDATE_DEPTH = 50


def rrf(
    dense: list[str],
    sparse: list[str],
    *,
    rank_constant: int = RANK_CONSTANT,
    dense_weight: float = 1.0,
    sparse_weight: float = 1.0,
) -> list[tuple[str, float]]:
    """Fuse unique ranked chunk IDs with 1-based ranks; absent ranks contribute zero."""
    if rank_constant < 1:
        raise ValueError("RRF rank constant must be positive")
    weights = (dense_weight, sparse_weight)
    if any(not math.isfinite(w) or w < 0 for w in weights) or not any(weights):
        raise ValueError("Invalid RRF weights")
    scores: dict[str, float] = defaultdict(float)
    for ranking, weight in zip((dense, sparse), weights, strict=True):
        if len(set(ranking)) != len(ranking):
            raise ValueError("Duplicate chunk ID within a ranking")
        if weight == 0:
            continue
        for rank, cid in enumerate(ranking, 1):
            scores[cid] += weight / (rank_constant + rank)
    return sorted(scores.items(), key=lambda entry: (-entry[1], entry[0]))


def load_cached_queries(
    root: Path,
    rows: list[dict[str, Any]],
) -> dict[str, list[float]]:
    """Require existing query embeddings; never contact an external API."""
    cache = root / "retrieval/query_cache" / f"{MODEL}-{DIMENSIONS}"
    vectors = {}
    for row in rows:
        key = digest(row["question"])
        path = cache / f"{key}.json"
        if not path.is_file():
            raise ValueError(f"Missing cached query embedding: {path}")
        record = read(path)
        vector = record["embedding"]
        if (
            record["key"] != key
            or record["model"] != MODEL
            or record["dimensions"] != DIMENSIONS
            or record["vector_sha256"] != digest(compact(vector))
        ):
            raise ValueError(f"Invalid cached query embedding: {path}")
        verify_vector(vector, DIMENSIONS)
        vectors[row["question_id"]] = vector
    return vectors


def dense_rank(
    client: Any,
    collection: str,
    vector: list[float],
    payloads: dict[str, dict[str, Any]],
    depth: int,
) -> list[tuple[str, float]]:
    models = importlib.import_module("qdrant_client.models")
    hits = client.query_points(
        collection_name=collection,
        query=vector,
        limit=depth,
        with_payload=True,
        with_vectors=False,
        search_params=models.SearchParams(exact=True),
    ).points
    results = []
    seen: set[str] = set()
    for hit in hits:
        pid = str(hit.id)
        if pid not in payloads or pid in seen or hit.payload != payloads[pid]:
            raise ValueError(f"Unexpected dense point: {pid}")
        seen.add(pid)
        results.append((payloads[pid]["chunk_id"], float(hit.score)))
    if len(results) != min(depth, len(payloads)):
        raise ValueError("Unexpected dense candidate count")
    return sorted(results, key=lambda entry: (-entry[1], entry[0]))


def evaluate(
    client: Any,
    manifest: dict[str, Any],
    payloads: dict[str, dict[str, Any]],
    index: BM25Index,
    rows: list[dict[str, Any]],
    gold: dict[str, list[Support]],
    vectors: dict[str, list[float]],
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    details: list[dict[str, Any]] = []
    all_chunks = list(index.chunks.values())
    for row in rows:
        qid = row["question_id"]
        started = perf_counter()
        dense = dense_rank(client, manifest["collection"], vectors[qid], payloads, CANDIDATE_DEPTH)
        sparse = index.rank(row["question"], CANDIDATE_DEPTH)
        fused = rrf([cid for cid, _ in dense], [cid for cid, _ in sparse])
        latency = (perf_counter() - started) * 1000
        dense_ranks = {cid: rank for rank, (cid, _) in enumerate(dense, 1)}
        sparse_ranks = {cid: rank for rank, (cid, _) in enumerate(sparse, 1)}
        top = fused[: max(KS)]
        ranked = [index.chunks[cid] for cid, _ in top]
        detail: dict[str, Any] = {
            "question_id": qid,
            "question_type": row["question_type"],
            "answerable": row["answerable"],
            "latency_ms": latency,
            "top_score": top[0][1] if top else 0.0,
            "dense_candidates": [{"chunk_id": cid, "score": score} for cid, score in dense],
            "sparse_candidates": [{"chunk_id": cid, "score": score} for cid, score in sparse],
            "ranked": [
                {
                    "rank": rank,
                    "chunk_id": cid,
                    "score": score,
                    "dense_rank": dense_ranks.get(cid),
                    "sparse_rank": sparse_ranks.get(cid),
                    "complete_support": relevant(index.chunks[cid], gold[qid]),
                }
                for rank, (cid, score) in enumerate(top, 1)
            ],
        }
        if gold[qid]:
            ideal = sum(relevant(chunk, gold[qid]) for chunk in all_chunks)
            detail["ideal_relevant_chunks"] = ideal
            detail["oracle_all_evidence"] = all(
                supported(support, all_chunks) for support in gold[qid]
            )
            for k in KS:
                for key, value in metrics(ranked, gold[qid], ideal, k).items():
                    detail[f"{key}_at_{k}"] = value
        details.append(detail)
    positives = [d for d in details if d["answerable"]]
    negatives = [d for d in details if not d["answerable"]]
    if not positives:
        raise ValueError("No answerable queries")
    summary: dict[str, float] = {
        key: mean(d[key] for d in positives) for key in positives[0] if "_at_" in key
    }
    for kind in sorted({d["question_type"] for d in positives}):
        subset = [d for d in positives if d["question_type"] == kind]
        summary[f"{kind}_recall_evidence_at_5"] = mean(d["recall_evidence_at_5"] for d in subset)
        summary[f"{kind}_all_evidence_at_5"] = mean(d["all_evidence_at_5"] for d in subset)
    summary.update(
        {
            "answerable_count": float(len(positives)),
            "unanswerable_count": float(len(negatives)),
            "oracle_all_evidence": mean(d["oracle_all_evidence"] for d in positives),
            "mean_latency_ms": mean(d["latency_ms"] for d in details),
            "mean_top_score_answerable": mean(d["top_score"] for d in positives),
        }
    )
    if negatives:
        summary["mean_top_score_unanswerable"] = mean(d["top_score"] for d in negatives)
    return summary, details


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--db-path", type=Path, default=Path("/content/agrorag_qdrant"))
    parser.add_argument("--tracking-uri", required=True)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    rows, gold, benchmark = load_dev(args.root)
    vectors = load_cached_queries(args.root, rows)
    print(f"DEV: {len(rows)} questions, {sum(bool(v) for v in gold.values())} answerable")
    print(f"Verified cached query embeddings: {len(vectors)}; API calls: 0", flush=True)
    qdrant = importlib.import_module("qdrant_client")
    with closing(qdrant.QdrantClient(path=str(args.db_path))) as client:
        prepared = []
        for strategy in STRATEGIES:
            points, manifest = load_strategy(args.root, strategy, 512, 64)
            name = manifest["collection"]
            if read(args.root / "retrieval/indexes" / f"{name}.json") != manifest:
                raise ValueError(f"Index manifest mismatch: {name}")
            if not client.collection_exists(name):
                raise ValueError(f"Missing Qdrant collection: {name}")
            config = client.get_collection(name).config.params.vectors
            if (
                config.size != DIMENSIONS
                or config.distance.value.lower() != "cosine"
                or client.count(collection_name=name, exact=True).count != len(points)
            ):
                raise ValueError(f"Qdrant configuration mismatch: {name}")
            chunks, chunk_manifest = load_chunks(args.root, strategy, benchmark)
            index = BM25Index(chunks)
            payloads = {point.point_id: point.payload for point in points}
            if (
                set(index.chunks) != {p["chunk_id"] for p in payloads.values()}
                or chunk_manifest["sha256"] != manifest["chunk_sha256"]
            ):
                raise ValueError("Dense/sparse chunk identity mismatch")
            prepared.append((manifest, payloads, index))
            print(f"{strategy}: {len(points)} matching chunks", flush=True)
        if args.plan_only:
            return 0
        mlflow = importlib.import_module("mlflow")
        mlflow.set_tracking_uri(args.tracking_uri)
        mlflow.set_experiment("AgroRAG - Hybrid Retrieval")
        for manifest, payloads, index in prepared:
            strategy = manifest["strategy"]
            summary, details = evaluate(client, manifest, payloads, index, rows, gold, vectors)
            with mlflow.start_run(run_name=f"rrf-{strategy}-dev") as run:
                params = {
                    **manifest,
                    "evaluation_version": VERSION,
                    "split": "dev",
                    "dev_sha256": benchmark["files_sha256"]["dev.jsonl"],
                    "relevance": "literal_quote_or_target_cell",
                    "search": "rrf_equal_weights",
                    "rank_constant": RANK_CONSTANT,
                    "candidate_depth": CANDIDATE_DEPTH,
                    "dense_weight": 1.0,
                    "sparse_weight": 1.0,
                    "bm25_k1": K1,
                    "bm25_b": B,
                    "bm25_tokenizer": TOKENIZER,
                    "k_values": ",".join(map(str, KS)),
                    "tie_break": "chunk_id_ascending",
                    "dense_search": "exact_cosine",
                }
                mlflow.log_params(params)
                mlflow.log_metrics(summary)
                folder = args.root / "retrieval/evaluations" / VERSION / run.info.run_id
                folder.mkdir(parents=True, exist_ok=False)
                result = {"params": params, "metrics": summary, "run_id": run.info.run_id}
                write_once(folder / "summary.json", compact(result) + "\n")
                write_once(
                    folder / "per_query.jsonl",
                    "".join(compact(detail) + "\n" for detail in details),
                )
                print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
