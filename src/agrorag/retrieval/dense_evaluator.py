"""Evaluate the frozen DEV split against verified Qdrant dense collections."""

from __future__ import annotations

import argparse
import importlib
import json
import math
import re
from collections import Counter
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from time import perf_counter
from typing import Any

from agrorag.retrieval.chunking_engine import STRATEGIES, compact, digest, read, sha
from agrorag.retrieval.embedding_engine import DIMENSIONS, MODEL, verify_vector, write_once
from agrorag.retrieval.qdrant_indexer import load_rows, load_strategy

VERSION = "dense-eval-v1"
KS = (1, 3, 5, 10, 20)


@dataclass(frozen=True)
class Support:
    evidence_id: str
    # Each alternative is the non-whitespace character positions of a literal quote.
    alternatives: tuple[frozenset[int], ...] = ()
    cell: tuple[int, int] | None = None


def quote_support(eid: str, text: str, quote: str) -> Support:
    normalized = " ".join(quote.split())
    if not normalized:
        raise ValueError(f"Empty gold quote: {eid}")
    words = list(re.finditer(r"\S+", text))
    positions: list[int] = []
    for index, word in enumerate(words):
        if index:
            positions.append(-1)
        positions.extend(range(word.start(), word.end()))
    source = " ".join(word.group() for word in words)
    alternatives = []
    start = source.find(normalized)
    while start >= 0:
        alternatives.append(
            frozenset(p for p in positions[start : start + len(normalized)] if p >= 0)
        )
        start = source.find(normalized, start + 1)
    if not alternatives:
        raise ValueError(f"Gold quote not literal: {eid}")
    return Support(eid, tuple(alternatives))


def supports_for(
    item: dict[str, Any], checkpoint: dict[str, Any], catalog: dict[str, dict[str, Any]]
) -> list[Support]:
    ids = item["evidence_ids"]
    kind = item["question_type"]
    if checkpoint["review_status"] != "auto_approved":
        raise ValueError("Checkpoint is not approved")
    candidate = checkpoint["candidate"]
    if " ".join(candidate["question"].split()) != item["question"]:
        raise ValueError("Question/checkpoint mismatch")
    if not item["answerable"]:
        if kind != "unanswerable" or ids:
            raise ValueError("Invalid negative benchmark item")
        return []
    if kind == "numerical_tabular":
        target = checkpoint["target"]
        if ids != [target["evidence_id"]] or catalog[ids[0]]["type"] != "tables":
            raise ValueError("Table target mismatch")
        return [Support(ids[0], cell=(target["row"], target["col"]))]
    if kind in ("comparative", "multi_hop"):
        quotes = {q["evidence_id"]: q["text"] for q in candidate["support_quotes"]}
    else:
        quotes = {candidate["evidence_id"]: checkpoint["judge"]["evidence_quote"]}
    if set(quotes) != set(ids) or not ids:
        raise ValueError("Gold support identity mismatch")
    return [quote_support(eid, catalog[eid]["text"], quotes[eid]) for eid in ids]


def covered_positions(support: Support, chunks: list[dict[str, Any]]) -> set[int]:
    result: set[int] = set()
    for chunk in chunks:
        for span in chunk["evidence_spans"]:
            if span["evidence_id"] == support.evidence_id:
                for alt in support.alternatives:
                    result.update(p for p in alt if span["start"] <= p < span["end"])
    return result


def supported(support: Support, chunks: list[dict[str, Any]]) -> bool:
    if support.cell is not None:
        return any(
            (cell["row"], cell["col"]) == support.cell
            for chunk in chunks
            for span in chunk["evidence_spans"]
            if span["evidence_id"] == support.evidence_id
            for cell in span["table_cells"]
        )
    positions = covered_positions(support, chunks)
    return any(alt <= positions for alt in support.alternatives)


def relevant(chunk: dict[str, Any], gold: list[Support]) -> bool:
    return any(supported(support, [chunk]) for support in gold)


def metrics(
    ranked: list[dict[str, Any]], gold: list[Support], ideal_count: int, k: int
) -> dict[str, float]:
    if not gold or k < 1:
        raise ValueError("Metrics require answerable query and positive k")
    selected = ranked[:k]
    flags = [relevant(chunk, gold) for chunk in selected]
    found = sum(supported(support, selected) for support in gold)
    dcg = sum(flag / math.log2(i + 2) for i, flag in enumerate(flags))
    ideal = sum(1 / math.log2(i + 2) for i in range(min(k, ideal_count)))
    return {
        "precision": sum(flags) / k,
        "recall_evidence": found / len(gold),
        "hit_evidence": float(found > 0),
        "all_evidence": float(found == len(gold)),
        "mrr": next((1 / (i + 1) for i, flag in enumerate(flags) if flag), 0.0),
        "ndcg": dcg / ideal if ideal else 0.0,
    }


def load_dev(root: Path) -> tuple[list[dict[str, Any]], dict[str, list[Support]], dict[str, Any]]:
    evaluation = root / "evaluation"
    benchmark = read(evaluation / "benchmark_v1/manifest.json")
    if benchmark["version"] != "benchmark-v1":
        raise ValueError("Unexpected benchmark version")
    rows = load_rows(evaluation / "benchmark_v1/dev.jsonl", benchmark["files_sha256"]["dev.jsonl"])
    records = load_rows(evaluation / "evidence_catalog_v1.jsonl", benchmark["catalog_sha256"])
    catalog = {r["evidence_id"]: r for r in records}
    if (
        len(catalog) != len(records)
        or len(rows) != benchmark["dev_count"]
        or len({r["question_id"] for r in rows}) != len(rows)
        or Counter(r["question_type"] for r in rows) != benchmark["dev_types"]
        or any(r["split"] != "dev" for r in rows)
    ):
        raise ValueError("DEV/catalog integrity mismatch")
    gold = {}
    for row in rows:
        path = (evaluation / row["checkpoint"]).resolve()
        if not path.is_relative_to(evaluation.resolve()):
            raise ValueError("Checkpoint outside evaluation root")
        if sha(path.read_bytes()) != row["checkpoint_sha256"]:
            raise ValueError(f"Checkpoint checksum mismatch: {path}")
        checkpoint = read(path)
        if any(checkpoint[key] != benchmark[key] for key in ("corpus_sha256", "catalog_sha256")):
            raise ValueError("Checkpoint corpus mismatch")
        gold[row["question_id"]] = supports_for(row, checkpoint, catalog)
    return rows, gold, benchmark


def query_vectors(root: Path, rows: list[dict[str, Any]]) -> dict[str, list[float]]:
    folder = root / "retrieval/query_cache" / f"{MODEL}-{DIMENSIONS}"
    folder.mkdir(parents=True, exist_ok=True)
    texts = {digest(row["question"]): row["question"] for row in rows}
    vectors: dict[str, list[float]] = {}
    for key in texts:
        path = folder / f"{key}.json"
        if path.exists():
            record = read(path)
            vector = record["embedding"]
            if (
                record["model"] != MODEL
                or record["key"] != key
                or record["dimensions"] != DIMENSIONS
                or record["vector_sha256"] != digest(compact(vector))
            ):
                raise ValueError(f"Invalid query cache: {path}")
            verify_vector(vector, DIMENSIONS)
            vectors[key] = vector
    pending = [key for key in texts if key not in vectors]
    print(f"Query embeddings: {len(vectors)} cached, {len(pending)} pending", flush=True)
    if pending:
        client = importlib.import_module("openai").OpenAI()
        response = client.embeddings.create(
            model=MODEL, dimensions=DIMENSIONS, input=[texts[key] for key in pending]
        )
        by_index = {item.index: item.embedding for item in response.data}
        if (
            response.model != MODEL
            or len(response.data) != len(pending)
            or set(by_index) != set(range(len(pending)))
        ):
            raise ValueError("Query embedding response mismatch")
        for index, key in enumerate(pending):
            vector = by_index[index]
            verify_vector(vector, DIMENSIONS)
            record = {
                "model": MODEL,
                "dimensions": DIMENSIONS,
                "key": key,
                "embedding": vector,
                "vector_sha256": digest(compact(vector)),
            }
            write_once(folder / f"{key}.json", compact(record) + "\n")
            vectors[key] = vector
    return {row["question_id"]: vectors[digest(row["question"])] for row in rows}


def evaluate(
    client: Any,
    manifest: dict[str, Any],
    payloads: dict[str, dict[str, Any]],
    rows: list[dict[str, Any]],
    gold: dict[str, list[Support]],
    vectors: dict[str, list[float]],
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    name = manifest["collection"]
    models = importlib.import_module("qdrant_client.models")
    details: list[dict[str, Any]] = []
    all_chunks = list(payloads.values())
    for row in rows:
        qid = row["question_id"]
        started = perf_counter()
        hits = client.query_points(
            collection_name=name,
            query=vectors[qid],
            limit=max(KS),
            with_payload=True,
            with_vectors=False,
            search_params=models.SearchParams(exact=True),
        ).points
        latency = (perf_counter() - started) * 1000
        ranked = []
        results = []
        seen: set[str] = set()
        for rank, hit in enumerate(hits, 1):
            pid = str(hit.id)
            if pid in seen or pid not in payloads or hit.payload != payloads[pid]:
                raise ValueError(f"Unexpected ranked point: {pid}")
            seen.add(pid)
            ranked.append(payloads[pid])
            results.append(
                {
                    "rank": rank,
                    "chunk_id": hit.payload["chunk_id"],
                    "score": float(hit.score),
                    "complete_support": relevant(hit.payload, gold[qid]),
                }
            )
        if len(ranked) != min(max(KS), len(payloads)):
            raise ValueError("Unexpected search result count")
        detail: dict[str, Any] = {
            "question_id": qid,
            "question_type": row["question_type"],
            "answerable": row["answerable"],
            "latency_ms": latency,
            "top_score": results[0]["score"],
            "ranked": results,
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
    summary = {key: mean(d[key] for d in positives) for key in positives[0] if "_at_" in key}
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
    positives = sum(bool(gold[row["question_id"]]) for row in rows)
    print(f"DEV: {len(rows)} questions, {positives} answerable", flush=True)
    qdrant = importlib.import_module("qdrant_client")
    with closing(qdrant.QdrantClient(path=str(args.db_path))) as client:
        prepared = []
        for strategy in STRATEGIES:
            points, manifest = load_strategy(args.root, strategy, 512, 64)
            name = manifest["collection"]
            index_path = args.root / "retrieval/indexes" / f"{name}.json"
            if read(index_path) != manifest or not client.collection_exists(name):
                raise ValueError(f"Missing or incompatible index: {name}")
            config = client.get_collection(name).config.params.vectors
            if (
                config.size != DIMENSIONS
                or config.distance.value.lower() != "cosine"
                or client.count(collection_name=name, exact=True).count != len(points)
            ):
                raise ValueError(f"Index configuration mismatch: {name}")
            payloads = {p.point_id: p.payload for p in points}
            prepared.append((manifest, payloads))
            print(f"{strategy}: {len(points)} verified manifest points", flush=True)
        if args.plan_only:
            return 0
        embeddings = query_vectors(args.root, rows)
        mlflow = importlib.import_module("mlflow")
        mlflow.set_tracking_uri(args.tracking_uri)
        mlflow.set_experiment("AgroRAG - Dense Retrieval")
        for manifest, payloads in prepared:
            strategy = manifest["strategy"]
            summary, details = evaluate(client, manifest, payloads, rows, gold, embeddings)
            with mlflow.start_run(run_name=f"dense-{strategy}-dev") as run:
                params = {
                    **manifest,
                    "evaluation_version": VERSION,
                    "split": "dev",
                    "dev_sha256": benchmark["files_sha256"]["dev.jsonl"],
                    "relevance": "literal_quote_or_target_cell",
                    "search": "exact_cosine",
                    "k_values": ",".join(map(str, KS)),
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
                # Only hashes, parameters and metrics enter MLflow. Detailed ranks stay in Drive.
                print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
