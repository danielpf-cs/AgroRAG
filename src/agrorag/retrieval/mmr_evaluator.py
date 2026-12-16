"""Evaluate diversity-aware MMR on frozen DEV rankings and cached chunk vectors."""

from __future__ import annotations

import argparse
import importlib
import json
import math
import uuid
from pathlib import Path
from statistics import mean
from typing import Any

from agrorag.retrieval.chunking_engine import compact, read, sha
from agrorag.retrieval.dense_evaluator import KS, Support, load_dev, metrics, relevant, supported
from agrorag.retrieval.embedding_engine import write_once
from agrorag.retrieval.qdrant_indexer import load_strategy
from agrorag.retrieval.rrf_evaluator import rrf
from agrorag.retrieval.sparse_evaluator import load_chunks
from agrorag.retrieval.weighted_rrf_evaluator import evaluate_weight, load_source

VERSION = "mmr-eval-v1"
LAMBDAS = (1.0, 0.95, 0.9, 0.8, 0.7, 0.6, 0.5)
DEPTH = 50


def mmr(
    ranked: list[tuple[str, float]],
    similarities: Any,
    weight: float,
    limit: int,
) -> list[tuple[str, float]]:
    """Greedy MMR; first pick is always the most relevant; ties retain source order."""
    if not 0 <= weight <= 1 or limit < 1:
        raise ValueError("Invalid MMR parameters")
    if similarities.shape != (len(ranked), len(ranked)):
        raise ValueError("Similarity matrix shape mismatch")
    if len({cid for cid, _ in ranked}) != len(ranked):
        raise ValueError("Duplicate candidate IDs")
    if not ranked:
        return []
    scores = [score for _, score in ranked]
    if any(not math.isfinite(score) for score in scores):
        raise ValueError("Invalid relevance scores")
    lo, hi = min(scores), max(scores)
    rel = [(score - lo) / (hi - lo) if hi > lo else 1.0 for score in scores]
    selected: list[int] = []
    remaining = list(range(len(ranked)))
    result = []
    while remaining and len(selected) < limit:
        values = {
            i: weight * rel[i]
            - (1 - weight)
            * max(
                (max(0.0, min(1.0, float(similarities[i, j]))) for j in selected),
                default=0.0,
            )
            for i in remaining
        }
        chosen = max(remaining, key=lambda i: values[i]) if selected else remaining[0]
        result.append((ranked[chosen][0], values[chosen]))
        selected.append(chosen)
        remaining.remove(chosen)
    return result


def prepare(
    source: dict[str, dict[str, Any]],
    vectors: dict[str, list[float]],
    dense_weight: float,
) -> dict[str, tuple[list[tuple[str, float]], Any]]:
    np = importlib.import_module("numpy")
    pools = {}
    for qid, detail in source.items():
        ranked = rrf(
            [c["chunk_id"] for c in detail["dense_candidates"]],
            [c["chunk_id"] for c in detail["sparse_candidates"]],
            dense_weight=dense_weight,
            sparse_weight=1 - dense_weight,
        )[:DEPTH]
        if ranked:
            matrix = np.asarray([vectors[cid] for cid, _ in ranked], dtype=np.float64)
            matrix = matrix / np.linalg.norm(matrix, axis=1, keepdims=True)
            similarity = matrix @ matrix.T
        else:
            similarity = np.empty((0, 0))
        pools[qid] = (ranked, similarity)
    return pools


def evaluate(
    rows: list[dict[str, Any]],
    gold: dict[str, list[Support]],
    chunks: dict[str, dict[str, Any]],
    pools: dict[str, tuple[list[tuple[str, float]], Any]],
    ideal: dict[str, int],
    oracle: dict[str, bool],
    weight: float,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    details: list[dict[str, Any]] = []
    for row in rows:
        qid = row["question_id"]
        ranking, similarity = pools[qid]
        selected = mmr(ranking, similarity, weight, max(KS))
        selected_chunks = [chunks[cid] for cid, _ in selected]
        source_rank = {cid: rank for rank, (cid, _) in enumerate(ranking, 1)}
        detail: dict[str, Any] = {
            "question_id": qid,
            "question_type": row["question_type"],
            "answerable": row["answerable"],
            "ranked": [
                {
                    "rank": rank,
                    "chunk_id": cid,
                    "score": score,
                    "source_rank": source_rank[cid],
                    "complete_support": relevant(chunks[cid], gold[qid]),
                }
                for rank, (cid, score) in enumerate(selected, 1)
            ],
        }
        if gold[qid]:
            detail["ideal_relevant_chunks"] = ideal[qid]
            detail["oracle_all_evidence"] = oracle[qid]
            for k in KS:
                for key, value in metrics(selected_chunks, gold[qid], ideal[qid], k).items():
                    detail[f"{key}_at_{k}"] = value
        details.append(detail)
    positives = [d for d in details if d["answerable"]]
    if not positives:
        raise ValueError("No answerable questions")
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
            "unanswerable_count": float(len(details) - len(positives)),
            "oracle_all_evidence": mean(d["oracle_all_evidence"] for d in positives),
        }
    )
    return summary, details


def selection_key(result: dict[str, Any]) -> tuple[float, float, float, float, float, float]:
    m, p = result["metrics"], result["params"]
    return (
        -float(m["recall_evidence_at_5"]),
        -float(m["all_evidence_at_5"]),
        -float(m["mrr_at_5"]),
        -float(m["ndcg_at_5"]),
        -float(p["mmr_lambda"]),
        float(p["dense_weight"]),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--tracking-uri", required=True)
    parser.add_argument("--sweep-id", required=True, type=uuid.UUID)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    rows, gold, benchmark = load_dev(args.root)
    sweep_path = (
        args.root / "retrieval/evaluations/weighted-rrf-v1/sweeps" / f"{args.sweep_id}.json"
    )
    sweep = read(sweep_path)
    if sweep["split"] != "dev" or sweep["sweep_id"] != str(args.sweep_id):
        raise ValueError("Invalid source sweep")
    best = sweep["best"]
    strategy = best["params"]["strategy"]
    if best["params"]["dense_weight"] == 0:
        raise ValueError("Expected a nonzero dense weight for hybrid comparison")
    controls = [
        r
        for r in sweep["results"]
        if r["params"]["strategy"] == strategy and r["params"]["dense_weight"] == 0
    ]
    if len(controls) != 1:
        raise ValueError("Missing unique same-strategy BM25 control")
    baselines = [best, controls[0]]
    chunks, manifest = load_chunks(args.root, strategy, benchmark)
    points, vector_manifest = load_strategy(args.root, strategy, 512, 64)
    by_id = {c["chunk_id"]: c for c in chunks}
    vectors = {p.payload["chunk_id"]: p.vector for p in points}
    if set(by_id) != set(vectors):
        raise ValueError("Chunk/vector identity mismatch")
    source, rankings, checksum = load_source(
        args.root, best["params"]["source_run_id"], strategy, benchmark, rows, chunks, manifest
    )
    ideal = {
        qid: sum(relevant(chunk, support) for chunk in chunks)
        for qid, support in gold.items()
        if support
    }
    oracle = {
        qid: all(supported(s, chunks) for s in support) for qid, support in gold.items() if support
    }
    prepared = []
    for baseline in baselines:
        params = baseline["params"]
        if (
            params["source_run_id"] != source["run_id"]
            or params["source_candidates_sha256"] != checksum
            or params["split"] != "dev"
            or params["evaluation_version"] != "weighted-rrf-v1"
            or params["sweep_id"] != str(args.sweep_id)
            or any(params.get(k) != v for k, v in vector_manifest.items())
            or params["dev_sha256"] != benchmark["files_sha256"]["dev.jsonl"]
        ):
            raise ValueError("Incompatible weighted baseline")
        dense_weight = float(params["dense_weight"])
        reference, reference_details = evaluate_weight(
            rows,
            gold,
            by_id,
            rankings,
            ideal,
            oracle,
            dense_weight,
        )
        pools = prepare(rankings, vectors, dense_weight)
        replay, replay_details = evaluate(rows, gold, by_id, pools, ideal, oracle, 1.0)
        if any(
            not math.isclose(value, baseline["metrics"][key], abs_tol=1e-12)
            or not math.isclose(value, replay[key], abs_tol=1e-12)
            for key, value in reference.items()
        ):
            raise ValueError("MMR lambda=1 baseline metric mismatch")
        for original, reranked in zip(reference_details, replay_details, strict=True):
            if [r["chunk_id"] for r in original["ranked"]] != [
                r["chunk_id"] for r in reranked["ranked"]
            ]:
                raise ValueError("MMR lambda=1 baseline ranking mismatch")
        prepared.append((baseline, pools))
        print(f"dense={dense_weight:.1f}: lambda=1 baseline reproduced", flush=True)
    print(f"Planned: {len(prepared) * len(LAMBDAS)} trials; API/Qdrant calls: 0")
    if args.plan_only:
        return 0
    mlflow = importlib.import_module("mlflow")
    mlflow.set_tracking_uri(args.tracking_uri)
    mlflow.set_experiment("AgroRAG - MMR")
    sweep_id = str(uuid.uuid4())
    results = []
    for baseline, candidate_pools in prepared:
        dense_weight = float(baseline["params"]["dense_weight"])
        for lam in LAMBDAS:
            summary, trial_details = evaluate(
                rows,
                gold,
                by_id,
                candidate_pools,
                ideal,
                oracle,
                lam,
            )
            name = f"mmr-{strategy}-dense-{dense_weight:.1f}-lambda-{lam:.2f}-dev"
            with mlflow.start_run(run_name=name) as run:
                run_params = {
                    **baseline["params"],
                    "source_weighted_run_id": baseline["run_id"],
                    "source_sweep_id": str(args.sweep_id),
                    "source_sweep_sha256": sha(sweep_path.read_bytes()),
                    "evaluation_version": VERSION,
                    "search": "mmr_replay",
                    "mmr_lambda": lam,
                    "mmr_depth": DEPTH,
                    "mmr_relevance": "pool_minmax_rrf",
                    "mmr_redundancy": "nonnegative_cosine",
                    "mmr_tie_break": "original_rank",
                    "sweep_id": sweep_id,
                }
                mlflow.log_params(run_params)
                mlflow.log_metrics(summary)
                result = {"run_id": run.info.run_id, "params": run_params, "metrics": summary}
                folder = args.root / "retrieval/evaluations" / VERSION / run.info.run_id
                folder.mkdir(parents=True, exist_ok=False)
                write_once(folder / "summary.json", compact(result) + "\n")
                write_once(
                    folder / "per_query.jsonl", "".join(compact(d) + "\n" for d in trial_details)
                )
                results.append(result)
                print(
                    f"dense={dense_weight:.1f} lambda={lam:.2f} "
                    f"recall@5={summary['recall_evidence_at_5']:.4f} "
                    f"all@5={summary['all_evidence_at_5']:.4f} "
                    f"MRR@5={summary['mrr_at_5']:.4f}",
                    flush=True,
                )
    ordered = sorted(results, key=selection_key)
    report = {
        "sweep_id": sweep_id,
        "split": "dev",
        "selection": "recall@5, all@5, MRR@5, nDCG@5, higher lambda, lower dense weight",
        "best": ordered[0],
        "results": ordered,
    }
    folder = args.root / "retrieval/evaluations" / VERSION / "sweeps"
    folder.mkdir(parents=True, exist_ok=True)
    write_once(folder / f"{sweep_id}.json", compact(report) + "\n")
    print("Best DEV configuration:", json.dumps(ordered[0], indent=2), flush=True)
    print(f"Sweep report: {folder / (sweep_id + '.json')}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
