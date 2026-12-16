"""Tune weighted RRF on the saved, frozen DEV candidate rankings without API calls."""

from __future__ import annotations

import argparse
import importlib
import json
import math
import re
import uuid
from pathlib import Path
from statistics import mean
from typing import Any

from agrorag.retrieval.chunking_engine import STRATEGIES, compact, read, sha
from agrorag.retrieval.dense_evaluator import KS, Support, load_dev, metrics, relevant, supported
from agrorag.retrieval.embedding_engine import write_once
from agrorag.retrieval.rrf_evaluator import CANDIDATE_DEPTH, RANK_CONSTANT, rrf
from agrorag.retrieval.sparse_evaluator import load_chunks

VERSION = "weighted-rrf-v1"
WEIGHTS = tuple(i / 10 for i in range(11))


def candidate_ids(
    candidates: list[dict[str, Any]],
    allowed: set[str],
    *,
    dense: bool,
) -> list[str]:
    ids = [c["chunk_id"] for c in candidates]
    if (
        len(set(ids)) != len(ids)
        or not set(ids) <= allowed
        or len(ids) > CANDIDATE_DEPTH
        or (dense and len(ids) != min(CANDIDATE_DEPTH, len(allowed)))
        or any(not math.isfinite(c["score"]) or (not dense and c["score"] <= 0) for c in candidates)
    ):
        raise ValueError("Invalid candidate rankings")
    return ids


def load_source(
    root: Path,
    run_id: str,
    strategy: str,
    benchmark: dict[str, Any],
    rows: list[dict[str, Any]],
    chunks: list[dict[str, Any]],
    manifest: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, dict[str, Any]], str]:
    if not re.fullmatch(r"[a-f0-9]{32}", run_id):
        raise ValueError("Invalid source run ID")
    folder = root / "retrieval/evaluations/rrf-eval-v1" / run_id
    result = read(folder / "summary.json")
    expected = {
        "strategy": strategy,
        "evaluation_version": "rrf-eval-v1",
        "corpus_sha256": benchmark["corpus_sha256"],
        "catalog_sha256": benchmark["catalog_sha256"],
        "dev_sha256": benchmark["files_sha256"]["dev.jsonl"],
        "chunk_sha256": manifest["sha256"],
        "split": "dev",
        "rank_constant": RANK_CONSTANT,
        "candidate_depth": CANDIDATE_DEPTH,
        "dense_weight": 1.0,
        "sparse_weight": 1.0,
        "relevance": "literal_quote_or_target_cell",
    }
    if result["run_id"] != run_id or any(
        result["params"].get(key) != value for key, value in expected.items()
    ):
        raise ValueError(f"Incompatible source run: {run_id}")
    raw = (folder / "per_query.jsonl").read_bytes()
    details = [json.loads(line) for line in raw.splitlines() if line.strip()]
    by_qid = {d["question_id"]: d for d in details}
    if len(details) != len(rows) or set(by_qid) != {r["question_id"] for r in rows}:
        raise ValueError("Source questions mismatch")
    allowed = {c["chunk_id"] for c in chunks}
    for row in rows:
        detail = by_qid[row["question_id"]]
        if any(detail[key] != row[key] for key in ("question_type", "answerable")):
            raise ValueError("Source question metadata mismatch")
        dense = candidate_ids(detail["dense_candidates"], allowed, dense=True)
        sparse = candidate_ids(detail["sparse_candidates"], allowed, dense=False)
        replay = rrf(dense, sparse)[: max(KS)]
        original = detail["ranked"]
        if len(replay) != len(original) or any(
            cid != old["chunk_id"] or not math.isclose(score, old["score"], abs_tol=1e-12)
            for (cid, score), old in zip(replay, original, strict=True)
        ):
            raise ValueError("Equal-weight ranked replay mismatch")
    return result, by_qid, sha(raw)


def evaluate_weight(
    rows: list[dict[str, Any]],
    gold: dict[str, list[Support]],
    chunks: dict[str, dict[str, Any]],
    source: dict[str, dict[str, Any]],
    ideal: dict[str, int],
    oracle: dict[str, bool],
    dense_weight: float,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    sparse_weight = 1.0 - dense_weight
    details: list[dict[str, Any]] = []
    for row in rows:
        qid = row["question_id"]
        saved = source[qid]
        ranked = rrf(
            [c["chunk_id"] for c in saved["dense_candidates"]],
            [c["chunk_id"] for c in saved["sparse_candidates"]],
            dense_weight=dense_weight,
            sparse_weight=sparse_weight,
        )[: max(KS)]
        selected = [chunks[cid] for cid, _ in ranked]
        detail: dict[str, Any] = {
            "question_id": qid,
            "question_type": row["question_type"],
            "answerable": row["answerable"],
            "ranked": [
                {
                    "rank": rank,
                    "chunk_id": cid,
                    "score": score,
                    "complete_support": relevant(chunks[cid], gold[qid]),
                }
                for rank, (cid, score) in enumerate(ranked, 1)
            ],
        }
        if gold[qid]:
            detail["ideal_relevant_chunks"] = ideal[qid]
            detail["oracle_all_evidence"] = oracle[qid]
            for k in KS:
                for key, value in metrics(selected, gold[qid], ideal[qid], k).items():
                    detail[f"{key}_at_{k}"] = value
        details.append(detail)
    positives = [d for d in details if d["answerable"]]
    if not positives:
        raise ValueError("No answerable items")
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


def selection_key(result: dict[str, Any]) -> tuple[float, float, float, float, float, str]:
    m = result["metrics"]
    p = result["params"]
    return (
        -float(m["recall_evidence_at_5"]),
        -float(m["all_evidence_at_5"]),
        -float(m["mrr_at_5"]),
        -float(m["ndcg_at_5"]),
        float(p["dense_weight"]),
        str(p["strategy"]),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--tracking-uri", required=True)
    parser.add_argument("--source-runs", nargs=3, required=True, metavar="RUN_ID")
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    rows, gold, benchmark = load_dev(args.root)
    if len(set(args.source_runs)) != len(STRATEGIES):
        raise ValueError("Source runs must be distinct")
    prepared = []
    for strategy, run_id in zip(STRATEGIES, args.source_runs, strict=True):
        chunks, manifest = load_chunks(args.root, strategy, benchmark)
        source, details, checksum = load_source(
            args.root, run_id, strategy, benchmark, rows, chunks, manifest
        )
        by_id = {c["chunk_id"]: c for c in chunks}
        ideal = {
            qid: sum(relevant(chunk, support) for chunk in chunks)
            for qid, support in gold.items()
            if support
        }
        oracle = {
            qid: all(supported(s, chunks) for s in support)
            for qid, support in gold.items()
            if support
        }
        replay, _ = evaluate_weight(rows, gold, by_id, details, ideal, oracle, 0.5)
        if any(
            not math.isclose(value, source["metrics"][key], abs_tol=1e-12)
            for key, value in replay.items()
        ):
            raise ValueError(f"Equal-weight metric replay mismatch: {strategy}")
        prepared.append((source, details, checksum, by_id, ideal, oracle))
        print(f"{strategy}: equal-weight baseline reproduced", flush=True)
    print(f"Planned: {len(prepared) * len(WEIGHTS)} trials; API/Qdrant calls: 0")
    if args.plan_only:
        return 0
    mlflow = importlib.import_module("mlflow")
    mlflow.set_tracking_uri(args.tracking_uri)
    mlflow.set_experiment("AgroRAG - Weighted RRF")
    sweep_id = str(uuid.uuid4())
    results = []
    for source, candidates, checksum, chunk_map, ideal, oracle in prepared:
        strategy = source["params"]["strategy"]
        for weight in WEIGHTS:
            summary, trial_details = evaluate_weight(
                rows, gold, chunk_map, candidates, ideal, oracle, weight
            )
            with mlflow.start_run(run_name=f"wrrf-{strategy}-dense-{weight:.1f}-dev") as run:
                params = {
                    **source["params"],
                    "evaluation_version": VERSION,
                    "search": "weighted_rrf_replay",
                    "dense_weight": weight,
                    "sparse_weight": 1 - weight,
                    "source_run_id": source["run_id"],
                    "source_candidates_sha256": checksum,
                    "sweep_id": sweep_id,
                }
                mlflow.log_params(params)
                mlflow.log_metrics(summary)
                result = {"run_id": run.info.run_id, "params": params, "metrics": summary}
                folder = args.root / "retrieval/evaluations" / VERSION / run.info.run_id
                folder.mkdir(parents=True, exist_ok=False)
                write_once(folder / "summary.json", compact(result) + "\n")
                write_once(
                    folder / "per_query.jsonl", "".join(compact(d) + "\n" for d in trial_details)
                )
                results.append(result)
                print(
                    f"{strategy} dense={weight:.1f} "
                    f"recall@5={summary['recall_evidence_at_5']:.4f} "
                    f"all@5={summary['all_evidence_at_5']:.4f} "
                    f"MRR@5={summary['mrr_at_5']:.4f}",
                    flush=True,
                )
    ordered = sorted(results, key=selection_key)
    report = {
        "sweep_id": sweep_id,
        "split": "dev",
        "selection": "recall@5, all_evidence@5, MRR@5, nDCG@5, lower dense weight, strategy",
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
