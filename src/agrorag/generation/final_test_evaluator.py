"""Evaluate the single DEV-selected AgroRAG configuration on frozen TEST."""

from __future__ import annotations

import argparse
import importlib
import json
from collections import Counter
from collections.abc import Callable
from contextlib import closing
from functools import partial
from pathlib import Path
from statistics import mean
from time import perf_counter
from typing import Any

from agrorag.generation import answer_evaluator as gen
from agrorag.generation import judge_evaluator as judge
from agrorag.retrieval.chunking_engine import compact, digest, read, sha
from agrorag.retrieval.dense_evaluator import (
    KS,
    Support,
    metrics,
    query_vectors,
    relevant,
    supported,
    supports_for,
)
from agrorag.retrieval.embedding_engine import write_once
from agrorag.retrieval.qdrant_indexer import index_points, load_rows, load_strategy
from agrorag.retrieval.rrf_evaluator import dense_rank, rrf
from agrorag.retrieval.sparse_evaluator import BM25Index, load_chunks

VERSION = "final-test-v1"
TEST_SHA = "95a5bdf2344c92a021fdfd014d9e4ff21e610c2e9ca7b5e2956b1b17934781c9"
PROMPT_SHA = "274019c1be8d0612456ada8ef54575a21ce229f6be93b04d08ba52cc6b389f1e"
JUDGE_SHA = "2767e38f446507e8f45505155df2000da734f876ee0018eac112cf3b8e9b5ddb"
JUDGE_RUN = "bc696f79437e4be1bed2ef2f8ba061ef"
GEN_RUN = "600b1a61cd4543bf8e258d1c2049e5ec"
WEIGHTED_RUN = "b3797c132e484352883626052dd6dc28"
WEIGHTED_SWEEP = "0d52b006-c189-42d8-9600-036a82933b27"
DEV_SHA = "0b08b1228dfad6faf62f6fd88c7ee842f15ce3910bdc1b50a8093778381d89c4"
TEST_TYPES = {
    "factual": 7,
    "conceptual": 4,
    "numerical_tabular": 3,
    "comparative": 3,
    "multi_hop": 1,
    "unanswerable": 2,
}


def require(actual: dict[str, Any], expected: dict[str, Any], label: str) -> None:
    if any(actual.get(key) != value for key, value in expected.items()):
        raise ValueError(f"{label} mismatch")


def configuration(root: Path) -> tuple[dict[str, Any], str]:
    path = root / "generation/frozen/final_config_v1.json"
    config = read(path)
    require(
        config,
        {
            "version": "agrorag-final-v1",
            "selected_using": "dev",
            "mmr_enabled": False,
            "reranker_enabled": False,
        },
        "Frozen configuration",
    )
    weighted = config["retrieval"]
    judged = config["generation_and_judge"]
    require(weighted, {"run_id": WEIGHTED_RUN}, "Weighted winner")
    require(judged, {"run_id": JUDGE_RUN}, "Judge winner")
    require(
        weighted["params"],
        {
            "split": "dev",
            "strategy": "hybrid",
            "max_tokens": 512,
            "overlap": 64,
            "dense_weight": 0.3,
            "sparse_weight": 0.7,
            "rank_constant": 60,
            "candidate_depth": 50,
            "bm25_k1": 1.2,
            "bm25_b": 0.75,
            "bm25_tokenizer": "unicode-casefold-accent-fold-decimal-v1",
            "model": "text-embedding-3-small",
            "dimensions": 1536,
            "distance": "cosine",
            "dense_search": "exact_cosine",
            "dev_sha256": DEV_SHA,
            "tie_break": "chunk_id_ascending",
        },
        "Retrieval parameters",
    )
    require(
        judged["params"],
        {
            "split": "dev",
            "pilot": False,
            "top_k": 5,
            "generation_model": "gpt-6-luna",
            "reasoning_effort": "none",
            "max_output_tokens": 2500,
            "generation_run_id": GEN_RUN,
            "judge_model": "gpt-6.1-terra",
            "judge_effort": "low",
            "prompt_sha256": PROMPT_SHA,
            "judge_prompt_sha256": JUDGE_SHA,
            "source_weighted_run_id": WEIGHTED_RUN,
            "dev_sha256": DEV_SHA,
            "strategy": "hybrid",
            "dense_weight": 0.3,
            "sparse_weight": 0.7,
        },
        "Generation/judge parameters",
    )
    require(judged["metrics"], {"questions": 40, "strict_pass_rate": 0.85}, "DEV result")
    sweep = read(root / "retrieval/evaluations/weighted-rrf-v1/sweeps" / f"{WEIGHTED_SWEEP}.json")
    saved_judge = read(
        root / "generation/evaluations/generation-judge-v1" / JUDGE_RUN / "summary.json"
    )
    if weighted != sweep["best"] or judged != saved_judge:
        raise ValueError("Frozen configuration differs from recorded DEV winners")
    if digest(config["generation_prompt"]) != PROMPT_SHA or digest(judge.PROMPT) != JUDGE_SHA:
        raise ValueError("Frozen prompt mismatch")
    return config, digest(compact(config))


def load_test(
    root: Path,
) -> tuple[list[dict[str, Any]], dict[str, list[Support]], dict[str, Any]]:
    evaluation = root / "evaluation"
    folder = evaluation / "benchmark_v1"
    benchmark = read(folder / "manifest.json")
    require(
        benchmark,
        {
            "version": "benchmark-v1",
            "test_count": 20,
            "test_types": TEST_TYPES,
            "dev_count": 40,
        },
        "Benchmark",
    )
    require(
        benchmark["files_sha256"],
        {
            "test.jsonl": TEST_SHA,
            "dev.jsonl": DEV_SHA,
        },
        "Benchmark checksums",
    )
    rows = load_rows(folder / "test.jsonl", TEST_SHA)
    dev = load_rows(folder / "dev.jsonl", DEV_SHA)
    catalog_rows = load_rows(evaluation / "evidence_catalog_v1.jsonl", benchmark["catalog_sha256"])
    catalog = {row["evidence_id"]: row for row in catalog_rows}
    ids = {row["question_id"] for row in rows}
    if (
        len(catalog) != len(catalog_rows)
        or len(ids) != len(rows)
        or len(rows) != 20
        or ids.intersection(row["question_id"] for row in dev)
        or Counter(row["question_type"] for row in rows) != TEST_TYPES
        or any(row["split"] != "test" for row in rows)
        or sum(bool(row["answerable"]) for row in rows) != 18
    ):
        raise ValueError("TEST integrity mismatch")
    gold = {}
    for row in rows:
        path = (evaluation / row["checkpoint"]).resolve()
        if not path.is_relative_to(evaluation.resolve()):
            raise ValueError("Checkpoint outside evaluation root")
        if sha(path.read_bytes()) != row["checkpoint_sha256"]:
            raise ValueError("Checkpoint checksum mismatch")
        checkpoint = read(path)
        require(
            checkpoint,
            {key: benchmark[key] for key in ("corpus_sha256", "catalog_sha256")},
            "Checkpoint corpus",
        )
        gold[row["question_id"]] = supports_for(row, checkpoint, catalog)
    return rows, gold, benchmark


def cache_call(
    folder: Path,
    identity: dict[str, Any],
    call: Callable[[], dict[str, Any]],
) -> tuple[dict[str, Any], bool]:
    path = folder / f"{digest(compact(identity))}.json"
    if path.exists():
        saved = read(path)
        if saved["identity"] != identity:
            raise ValueError("Cache identity mismatch")
        return saved["result"], True
    result = call()
    write_once(path, compact({"identity": identity, "result": result}) + "\n")
    return result, False


def generate_frozen(client: Any, content: str, prompt: str) -> dict[str, Any]:
    original = gen.PROMPT
    try:
        gen.PROMPT = prompt
        return gen.generate(client, "gpt-6-luna", content)
    finally:
        gen.PROMPT = original


def retrieve(
    client: Any,
    collection: str,
    payloads: dict[str, dict[str, Any]],
    index: BM25Index,
    row: dict[str, Any],
    vector: list[float],
    gold: list[Support],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    started = perf_counter()
    dense = dense_rank(client, collection, vector, payloads, 50)
    sparse = index.rank(row["question"], 50)
    fused = rrf(
        [cid for cid, _ in dense],
        [cid for cid, _ in sparse],
        dense_weight=0.3,
        sparse_weight=0.7,
        rank_constant=60,
    )
    latency = (perf_counter() - started) * 1000
    context = gen.context_for(index.chunks, fused, 5)
    detail: dict[str, Any] = {
        "question_id": row["question_id"],
        "question_type": row["question_type"],
        "answerable": row["answerable"],
        "latency_ms": latency,
        "dense_candidates": dense,
        "sparse_candidates": sparse,
        "ranked": fused[:20],
    }
    if gold:
        all_chunks = list(index.chunks.values())
        ranked = [index.chunks[cid] for cid, _ in fused[:20]]
        ideal = sum(relevant(chunk, gold) for chunk in all_chunks)
        detail["oracle_all_evidence"] = all(supported(s, all_chunks) for s in gold)
        for k in KS:
            for name, value in metrics(ranked, gold, ideal, k).items():
                detail[f"{name}_at_{k}"] = value
    return context, detail


def retrieval_summary(details: list[dict[str, Any]]) -> dict[str, float]:
    positives = [d for d in details if d["answerable"]]
    result: dict[str, float] = {
        f"retrieval_{key}": mean(d[key] for d in positives)
        for key in positives[0]
        if "_at_" in key or key == "oracle_all_evidence"
    }
    result["retrieval_mean_latency_ms"] = mean(d["latency_ms"] for d in details)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--tracking-uri", required=True)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    root = args.root
    config, config_hash = configuration(root)
    rows, gold, benchmark = load_test(root)
    params = config["retrieval"]["params"]
    points, manifest = load_strategy(root, "hybrid", 512, 64)
    require(params, manifest, "Frozen vectors")
    require(
        config["generation_and_judge"]["params"],
        {key: manifest[key] for key in ("corpus_sha256", "catalog_sha256", "chunk_sha256")},
        "Frozen generation corpus",
    )
    if read(root / "retrieval/indexes" / f"{manifest['collection']}.json") != manifest:
        raise ValueError("Stored index manifest mismatch")
    chunks, cm = load_chunks(root, "hybrid", benchmark)
    index = BM25Index(chunks)
    payloads = {p.point_id: p.payload for p in points}
    if cm["sha256"] != manifest["chunk_sha256"] or (
        set(index.chunks) != {p["chunk_id"] for p in payloads.values()}
    ):
        raise ValueError("Dense/sparse corpus mismatch")
    print(f"Frozen config: {config_hash}")
    print("TEST: 20 questions, 18 answerable; exactly one configuration")
    print("Top-5, 30/70 RRF, no MMR or reranker; 20 generations and 20 judgments")
    if args.plan_only:
        print("Plan only: no API calls or TEST results")
        return 0
    folder = root / "generation/evaluations" / VERSION / config_hash
    folder.mkdir(parents=True, exist_ok=True)
    summary_path = folder / "summary.json"
    if summary_path.exists():
        summary = read(summary_path)
        if summary["params"]["config_sha256"] != config_hash:
            raise ValueError("Final result configuration mismatch")
        if (
            sha((folder / "per_query.jsonl").read_bytes()) != summary["records_sha256"]
            or sha((folder / "retrieval.jsonl").read_bytes()) != summary["retrieval_sha256"]
        ):
            raise ValueError("Final result checksum mismatch")
        print(json.dumps(summary, indent=2))
        return 0
    cache = folder / "cache"
    cache.mkdir(exist_ok=True)
    qdrant = importlib.import_module("qdrant_client")
    prepared: list[dict[str, Any]] = []
    retrieval_details: list[dict[str, Any]] = []
    with closing(qdrant.QdrantClient(location=":memory:")) as client:
        index_points(client, manifest["collection"], points, 1536)
        vectors = query_vectors(root, rows)
        for row in rows:
            qid = row["question_id"]
            context, detail = retrieve(
                client,
                manifest["collection"],
                payloads,
                index,
                row,
                vectors[qid],
                gold[qid],
            )
            retrieval_details.append(detail)
            prepared.append(
                {
                    **row,
                    "context": context,
                    "gold_context_all": bool(gold[qid])
                    and all(
                        supported(s, [index.chunks[c["chunk_id"]] for c in context])
                        for s in gold[qid]
                    ),
                }
            )
    openai = importlib.import_module("openai")
    client = openai.OpenAI(max_retries=0, timeout=120)
    generated: list[dict[str, Any]] = []
    for row in prepared:
        content = gen.payload(row["question"], row["context"])
        identity = {
            "config": config_hash,
            "stage": "generation",
            "input": digest(content),
        }
        response, cached = cache_call(
            cache,
            identity,
            partial(generate_frozen, client, content, config["generation_prompt"]),
        )
        answer = gen.Answer.model_validate(response["answer"])
        errors = gen.validate(answer, row["context"])
        generated.append(
            {
                **row,
                **response,
                "citation_errors": errors,
                "structurally_valid": not errors,
                "generation_cache_hit": cached,
            }
        )
        print(f"Generated {len(generated)}/20; cache={cached}", flush=True)
    judged: list[dict[str, Any]] = []
    for row in generated:
        ref = judge.reference_for(root, row)
        content = judge.judge_payload(row, ref)
        identity = {"config": config_hash, "stage": "judge", "input": digest(content)}
        result, cached = cache_call(
            cache,
            identity,
            partial(judge.adjudicate, client, "gpt-6.1-terra", content),
        )
        verdict = judge.Judgment.model_validate(result["judgment"])
        judged.append(
            {
                **row,
                "reference_answer": ref,
                **verdict.model_dump(),
                **judge.outcome(row, verdict),
                "judge_result": result,
                "judge_cache_hit": cached,
            }
        )
        print(f"Judged {len(judged)}/20; cache={cached}", flush=True)
    scores = {**judge.aggregate(judged), **retrieval_summary(retrieval_details)}
    for key in ("input_tokens", "output_tokens"):
        scores[f"generation_{key}"] = float(sum(r["usage"].get(key, 0) for r in judged))
        scores[f"judge_{key}"] = float(sum(r["judge_result"]["usage"].get(key, 0) for r in judged))
    for kind in sorted(TEST_TYPES):
        subset = [r for r in judged if r["question_type"] == kind]
        scores[f"{kind}_strict_pass_rate"] = mean(float(r["strict_pass"]) for r in subset)
    log_params = {
        **params,
        "split": "test",
        "evaluation_version": VERSION,
        "config_sha256": config_hash,
        "test_sha256": TEST_SHA,
        "generation_model": "gpt-6-luna",
        "generation_prompt_sha256": PROMPT_SHA,
        "reasoning_effort": "none",
        "max_output_tokens": 2500,
        "judge_model": "gpt-6.1-terra",
        "judge_prompt_sha256": JUDGE_SHA,
        "judge_effort": "low",
        "judge_max_output_tokens": 2000,
        "top_k": 5,
        "mmr_enabled": False,
        "reranker_enabled": False,
        "dev_judge_run": JUDGE_RUN,
        "index_backend": "qdrant_local_in_memory",
    }
    mlflow = importlib.import_module("mlflow")
    mlflow.set_tracking_uri(args.tracking_uri)
    mlflow.set_experiment("AgroRAG - Final TEST")
    data = "".join(compact(record) + "\n" for record in judged)
    ranks = "".join(compact(record) + "\n" for record in retrieval_details)
    # One completed result per frozen config; progress caches allow interrupted runs to resume.
    # Until summary.json exists, these are uncommitted files; replace atomically on resume.
    for filename, contents in (("per_query.jsonl", data), ("retrieval.jsonl", ranks)):
        target = folder / filename
        temporary = target.with_suffix(".tmp")
        temporary.write_text(contents, encoding="utf-8")
        temporary.replace(target)
    with mlflow.start_run(run_name="agrorag-final-v1-test") as run:
        mlflow.log_params(log_params)
        mlflow.log_metrics(scores)
        summary = {
            "run_id": run.info.run_id,
            "params": log_params,
            "metrics": scores,
            "records_sha256": digest(data),
            "retrieval_sha256": digest(ranks),
        }
    write_once(summary_path, compact(summary) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
