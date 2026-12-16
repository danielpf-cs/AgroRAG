"""Compare cross-encoder candidate depths on frozen DEV; no OpenAI/Qdrant calls."""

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

from agrorag.retrieval.chunking_engine import compact, digest, read, sha
from agrorag.retrieval.dense_evaluator import KS, Support, load_dev, metrics, relevant, supported
from agrorag.retrieval.embedding_engine import write_once
from agrorag.retrieval.rrf_evaluator import rrf
from agrorag.retrieval.sparse_evaluator import load_chunks
from agrorag.retrieval.weighted_rrf_evaluator import evaluate_weight, load_source

VERSION = "rerank-eval-v1"
MODEL = "BAAI/bge-reranker-v2-m3"
DEPTHS = (0, 20, 50)
MAX_LENGTH = 1024


def source_pools(
    source: dict[str, dict[str, Any]],
    dense_weight: float,
) -> dict[str, list[tuple[str, float]]]:
    return {
        qid: rrf(
            [c["chunk_id"] for c in detail["dense_candidates"]],
            [c["chunk_id"] for c in detail["sparse_candidates"]],
            dense_weight=dense_weight,
            sparse_weight=1 - dense_weight,
        )[: max(DEPTHS)]
        for qid, detail in source.items()
    }


def rerank(
    pool: list[tuple[str, float]],
    scores: dict[str, float],
    depth: int,
) -> list[tuple[str, float]]:
    if depth not in DEPTHS:
        raise ValueError("Unsupported candidate depth")
    if depth == 0:
        return pool[: max(KS)]
    selected = pool[:depth]
    if any(cid not in scores or not math.isfinite(scores[cid]) for cid, _ in selected):
        raise ValueError("Missing or nonfinite reranker scores")
    return sorted(
        [(cid, scores[cid]) for cid, _ in selected],
        key=lambda item: -item[1],
    )[: max(KS)]


def evaluate(
    rows: list[dict[str, Any]],
    gold: dict[str, list[Support]],
    chunks: dict[str, dict[str, Any]],
    pools: dict[str, list[tuple[str, float]]],
    scores: dict[str, dict[str, float]],
    ideal: dict[str, int],
    oracle: dict[str, bool],
    depth: int,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    details: list[dict[str, Any]] = []
    for row in rows:
        qid = row["question_id"]
        pool = pools[qid]
        ranked = rerank(pool, scores.get(qid, {}), depth)
        selected = [chunks[cid] for cid, _ in ranked]
        source_rank = {cid: rank for rank, (cid, _) in enumerate(pool, 1)}
        detail: dict[str, Any] = {
            "question_id": qid,
            "question_type": row["question_type"],
            "answerable": row["answerable"],
            "pool_size": len(pool[:depth]) if depth else len(pool),
            "ranked": [
                {
                    "rank": rank,
                    "chunk_id": cid,
                    "score": score,
                    "source_rank": source_rank[cid],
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


def score_query(
    question: str,
    ids: list[str],
    chunks: dict[str, dict[str, Any]],
    tokenizer: Any,
    model: Any,
    torch: Any,
    batch_size: int,
) -> dict[str, float]:
    output: dict[str, float] = {}
    with torch.inference_mode():
        for start in range(0, len(ids), batch_size):
            batch = ids[start : start + batch_size]
            inputs = tokenizer(
                [question] * len(batch),
                [chunks[cid]["text"] for cid in batch],
                padding=True,
                truncation="only_second",
                max_length=MAX_LENGTH,
                return_tensors="pt",
            ).to("cuda")
            logits = model(**inputs).logits.float().reshape(-1).cpu().tolist()
            if len(logits) != len(batch) or any(not math.isfinite(x) for x in logits):
                raise ValueError("Unexpected model logits")
            output.update(zip(batch, logits, strict=True))
    return output


def cached_scores(
    folder: Path,
    identity: dict[str, Any],
    rows: list[dict[str, Any]],
    chunks: dict[str, dict[str, Any]],
    candidates: dict[str, list[str]],
    revision: str,
    batch_size: int,
) -> dict[str, dict[str, float]]:
    torch = importlib.import_module("torch")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required; enable GPU in Colab")
    transformers = importlib.import_module("transformers")
    tokenizer = None
    model = None
    scores: dict[str, dict[str, float]] = {}
    folder.mkdir(parents=True, exist_ok=True)
    for i, row in enumerate(rows, 1):
        qid = row["question_id"]
        ids = candidates[qid]
        inputs = {
            **identity,
            "query_sha256": digest(row["question"]),
            "candidate_sha256": digest(compact(ids)),
        }
        path = folder / f"{digest(compact(inputs))}.json"
        if path.exists():
            record = read(path)
            values = record["scores"]
            if (
                record["inputs"] != inputs
                or set(values) != set(ids)
                or record["scores_sha256"] != digest(compact(values))
                or any(not math.isfinite(x) for x in values.values())
            ):
                raise ValueError("Invalid score cache")
            status = "cached"
        else:
            if ids and model is None:
                tokenizer = transformers.AutoTokenizer.from_pretrained(
                    MODEL,
                    revision=revision,
                    trust_remote_code=False,
                )
                model = (
                    transformers.AutoModelForSequenceClassification.from_pretrained(
                        MODEL,
                        revision=revision,
                        trust_remote_code=False,
                        use_safetensors=True,
                    )
                    .half()
                    .to("cuda")
                    .eval()
                )
            values = (
                score_query(
                    row["question"],
                    ids,
                    chunks,
                    tokenizer,
                    model,
                    torch,
                    batch_size,
                )
                if ids
                else {}
            )
            write_once(
                path,
                compact(
                    {
                        "inputs": inputs,
                        "scores": values,
                        "scores_sha256": digest(compact(values)),
                    }
                )
                + "\n",
            )
            status = "scored"
        scores[qid] = values
        print(f"Query {i}/{len(rows)}: {len(ids)} pairs ({status})", flush=True)
    return scores


def selection_key(result: dict[str, Any]) -> tuple[float, float, float, float, int, float]:
    m, p = result["metrics"], result["params"]
    return (
        -float(m["recall_evidence_at_5"]),
        -float(m["all_evidence_at_5"]),
        -float(m["mrr_at_5"]),
        -float(m["ndcg_at_5"]),
        int(p["rerank_depth"]),
        float(p["dense_weight"]),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--tracking-uri", required=True)
    parser.add_argument("--sweep-id", type=uuid.UUID, required=True)
    parser.add_argument("--revision", default="main")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 1:
        raise ValueError("Batch size must be positive")
    rows, gold, benchmark = load_dev(args.root)
    path = args.root / "retrieval/evaluations/weighted-rrf-v1/sweeps" / f"{args.sweep_id}.json"
    sweep = read(path)
    if sweep["split"] != "dev" or sweep["sweep_id"] != str(args.sweep_id):
        raise ValueError("Invalid source sweep")
    best = sweep["best"]
    strategy = best["params"]["strategy"]
    controls = [
        r
        for r in sweep["results"]
        if r["params"]["strategy"] == strategy and r["params"]["dense_weight"] == 0
    ]
    if len(controls) != 1 or best["params"]["dense_weight"] == 0:
        raise ValueError("Expected hybrid winner and unique BM25 control")
    chunks, manifest = load_chunks(args.root, strategy, benchmark)
    by_id = {c["chunk_id"]: c for c in chunks}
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
    for baseline in [best, controls[0]]:
        params = baseline["params"]
        if (
            params["source_run_id"] != source["run_id"]
            or params["source_candidates_sha256"] != checksum
            or params["chunk_sha256"] != manifest["sha256"]
            or params["dev_sha256"] != benchmark["files_sha256"]["dev.jsonl"]
            or params["corpus_sha256"] != benchmark["corpus_sha256"]
            or params["catalog_sha256"] != benchmark["catalog_sha256"]
            or params["split"] != "dev"
            or params["sweep_id"] != str(args.sweep_id)
            or params["evaluation_version"] != "weighted-rrf-v1"
        ):
            raise ValueError("Incompatible weighted baseline")
        dense_weight = float(params["dense_weight"])
        pools = source_pools(rankings, dense_weight)
        reference, reference_details = evaluate_weight(
            rows,
            gold,
            by_id,
            rankings,
            ideal,
            oracle,
            dense_weight,
        )
        replay, replay_details = evaluate(rows, gold, by_id, pools, {}, ideal, oracle, 0)
        if any(
            not math.isclose(value, replay[key], abs_tol=1e-12)
            or not math.isclose(value, baseline["metrics"][key], abs_tol=1e-12)
            for key, value in reference.items()
        ):
            raise ValueError("Baseline metric mismatch")
        for original, reproduced in zip(reference_details, replay_details, strict=True):
            if original["ranked"] != [
                {k: v for k, v in r.items() if k != "source_rank"} for r in reproduced["ranked"]
            ]:
                raise ValueError("Baseline ranking mismatch")
        prepared.append((baseline, pools))
        print(f"dense={dense_weight:.1f}: baseline reproduced", flush=True)
    candidates = {
        row["question_id"]: sorted(
            {cid for _, pool_map in prepared for cid, _ in pool_map[row["question_id"]]}
        )
        for row in rows
    }
    print(f"Planned: {len(prepared) * len(DEPTHS)} trials")
    print(f"Unique query/chunk pairs: {sum(map(len, candidates.values()))}")
    if args.plan_only:
        return 0
    torch = importlib.import_module("torch")
    transformers = importlib.import_module("transformers")
    hub = importlib.import_module("huggingface_hub")
    revision = hub.HfApi().model_info(MODEL, revision=args.revision).sha
    if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("Unable to resolve model revision")
    if not torch.cuda.is_available():
        raise RuntimeError("Enable GPU in Colab")
    identity = {
        "model": MODEL,
        "revision": revision,
        "max_length": MAX_LENGTH,
        "dtype": "float16",
        "torch_version": str(torch.__version__),
        "transformers_version": str(transformers.__version__),
        "gpu": torch.cuda.get_device_name(0),
        "batch_size": args.batch_size,
        "chunk_sha256": manifest["sha256"],
        "version": VERSION,
    }
    print("Model identity:", json.dumps(identity), flush=True)
    cache = args.root / "retrieval/rerank_cache" / VERSION
    all_scores = cached_scores(cache, identity, rows, by_id, candidates, revision, args.batch_size)
    mlflow = importlib.import_module("mlflow")
    mlflow.set_tracking_uri(args.tracking_uri)
    mlflow.set_experiment("AgroRAG - Reranking")
    sweep_id = str(uuid.uuid4())
    results = []
    for baseline, candidate_pools in prepared:
        weight = float(baseline["params"]["dense_weight"])
        for depth in DEPTHS:
            summary, trial_details = evaluate(
                rows,
                gold,
                by_id,
                candidate_pools,
                all_scores,
                ideal,
                oracle,
                depth,
            )
            with mlflow.start_run(run_name=f"rerank-dense-{weight:.1f}-depth-{depth}") as run:
                run_params = {
                    **baseline["params"],
                    "source_weighted_run_id": baseline["run_id"],
                    "source_sweep_id": str(args.sweep_id),
                    "source_sweep_sha256": sha(path.read_bytes()),
                    "evaluation_version": VERSION,
                    "search": "cross_encoder_replay",
                    "rerank_depth": depth,
                    "reranker": MODEL if depth else "disabled",
                    "reranker_revision": revision,
                    "reranker_max_length": MAX_LENGTH,
                    "reranker_dtype": "float16",
                    "reranker_tie_break": "source_rank",
                    "reranker_environment": compact(identity),
                    "score_sha256": digest(compact(all_scores)),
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
                    f"dense={weight:.1f} depth={depth} "
                    f"recall@5={summary['recall_evidence_at_5']:.4f} "
                    f"all@5={summary['all_evidence_at_5']:.4f} "
                    f"MRR@5={summary['mrr_at_5']:.4f}",
                    flush=True,
                )
    ordered = sorted(results, key=selection_key)
    report = {
        "sweep_id": sweep_id,
        "split": "dev",
        "best": ordered[0],
        "results": ordered,
        "selection": "recall@5, all@5, MRR@5, nDCG@5, smaller depth, lower dense weight",
    }
    folder = args.root / "retrieval/evaluations" / VERSION / "sweeps"
    folder.mkdir(parents=True, exist_ok=True)
    write_once(folder / f"{sweep_id}.json", compact(report) + "\n")
    print("Best DEV configuration:", json.dumps(ordered[0], indent=2), flush=True)
    print(f"Sweep report: {folder / (sweep_id + '.json')}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
