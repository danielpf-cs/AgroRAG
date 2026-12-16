"""Run a deterministic lexical BM25 baseline on the frozen AgroRAG DEV split."""

from __future__ import annotations

import argparse
import importlib
import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from time import perf_counter
from typing import Any

from agrorag.retrieval.chunking_engine import ENCODING, STRATEGIES, compact, read
from agrorag.retrieval.chunking_engine import VERSION as CHUNK_VERSION
from agrorag.retrieval.dense_evaluator import KS, Support, load_dev, metrics, relevant, supported
from agrorag.retrieval.embedding_engine import write_once
from agrorag.retrieval.qdrant_indexer import load_rows

VERSION = "sparse-eval-v1"
TOKENIZER = "unicode-casefold-accent-fold-decimal-v1"
K1 = 1.2
B = 0.75
# Keep alphanumeric technical terms and decimal punctuation; separate other punctuation.
TOKEN_PATTERN = re.compile(r"[^\W_]+(?:[.,]\d+)*")


def tokenize(text: str) -> list[str]:
    normalized = unicodedata.normalize("NFKD", text.casefold())
    folded = "".join(c for c in normalized if not unicodedata.combining(c))
    return TOKEN_PATTERN.findall(folded)


class BM25Index:
    """Inverted index with positive Robertson/Lucene-style IDF and stable tie breaking."""

    def __init__(self, chunks: list[dict[str, Any]], *, k1: float = K1, b: float = B) -> None:
        if not math.isfinite(k1) or k1 <= 0 or not 0 <= b <= 1:
            raise ValueError("Invalid BM25 parameters")
        if not chunks:
            raise ValueError("Cannot index an empty corpus")
        self.k1 = k1
        self.b = b
        self.chunks = {str(chunk["chunk_id"]): chunk for chunk in chunks}
        if len(self.chunks) != len(chunks):
            raise ValueError("Duplicate chunk IDs")
        self.lengths: dict[str, int] = {}
        self.postings: dict[str, dict[str, int]] = defaultdict(dict)
        for cid, chunk in self.chunks.items():
            terms = tokenize(chunk["text"])
            self.lengths[cid] = len(terms)
            for term, count in Counter(terms).items():
                self.postings[term][cid] = count
        self.avgdl = mean(self.lengths.values())
        if not self.avgdl:
            raise ValueError("Corpus contains no lexical tokens")
        n = len(chunks)
        self.idf = {
            term: math.log1p((n - len(posting) + 0.5) / (len(posting) + 0.5))
            for term, posting in self.postings.items()
        }

    def rank(self, question: str, limit: int) -> list[tuple[str, float]]:
        """Return only positive-scoring matches, ordered by score then chunk ID."""
        if limit < 1:
            raise ValueError("Rank limit must be positive")
        scores: dict[str, float] = defaultdict(float)
        for term in sorted(set(tokenize(question))):
            if term not in self.postings:
                continue
            for cid, tf in self.postings[term].items():
                norm = self.k1 * (1 - self.b + self.b * self.lengths[cid] / self.avgdl)
                scores[cid] += self.idf[term] * tf * (self.k1 + 1) / (tf + norm)
        return sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))[:limit]


def load_chunks(
    root: Path,
    strategy: str,
    benchmark: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    folder = root / "retrieval/chunks" / f"{CHUNK_VERSION}-{strategy}-{ENCODING}-512-64"
    manifest = read(folder / "manifest.json")
    required = {
        "corpus_sha256": benchmark["corpus_sha256"],
        "catalog_sha256": benchmark["catalog_sha256"],
        "strategy": strategy,
        "version": CHUNK_VERSION,
        "encoding": ENCODING,
        "max_tokens": 512,
        "overlap": 64,
    }
    if any(manifest.get(key) != value for key, value in required.items()):
        raise ValueError(f"Incompatible chunk manifest: {strategy}")
    chunks = load_rows(folder / "chunks.jsonl", manifest["sha256"])
    if (
        not chunks
        or len(chunks) != manifest["chunks"]
        or len({chunk["chunk_id"] for chunk in chunks}) != len(chunks)
        or any(
            chunk["chunking_strategy"] != strategy
            or not chunk["evidence_ids"]
            or not isinstance(chunk["text"], str)
            or not chunk["text"].strip()
            for chunk in chunks
        )
    ):
        raise ValueError(f"Invalid chunk collection: {strategy}")
    return chunks, manifest


def evaluate(
    index: BM25Index,
    rows: list[dict[str, Any]],
    gold: dict[str, list[Support]],
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    details: list[dict[str, Any]] = []
    all_chunks = list(index.chunks.values())
    for row in rows:
        qid = row["question_id"]
        started = perf_counter()
        hits = index.rank(row["question"], max(KS))
        latency = (perf_counter() - started) * 1000
        ranked = [index.chunks[cid] for cid, _ in hits]
        detail: dict[str, Any] = {
            "question_id": qid,
            "question_type": row["question_type"],
            "answerable": row["answerable"],
            "latency_ms": latency,
            "top_score": hits[0][1] if hits else 0.0,
            "ranked": [
                {
                    "rank": rank,
                    "chunk_id": cid,
                    "score": score,
                    "complete_support": relevant(index.chunks[cid], gold[qid]),
                }
                for rank, (cid, score) in enumerate(hits, 1)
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
    positives = [detail for detail in details if detail["answerable"]]
    negatives = [detail for detail in details if not detail["answerable"]]
    if not positives:
        raise ValueError("DEV must contain answerable questions")
    summary: dict[str, float] = {
        key: mean(detail[key] for detail in positives) for key in positives[0] if "_at_" in key
    }
    for kind in sorted({detail["question_type"] for detail in positives}):
        subset = [detail for detail in positives if detail["question_type"] == kind]
        summary[f"{kind}_recall_evidence_at_5"] = mean(
            detail["recall_evidence_at_5"] for detail in subset
        )
        summary[f"{kind}_all_evidence_at_5"] = mean(
            detail["all_evidence_at_5"] for detail in subset
        )
    summary.update(
        {
            "answerable_count": float(len(positives)),
            "unanswerable_count": float(len(negatives)),
            "oracle_all_evidence": mean(d["oracle_all_evidence"] for d in positives),
            "mean_latency_ms": mean(d["latency_ms"] for d in details),
            "mean_top_score_answerable": mean(d["top_score"] for d in positives),
            "queries_without_matches": float(sum(not d["ranked"] for d in details)),
        }
    )
    if negatives:
        summary["mean_top_score_unanswerable"] = mean(d["top_score"] for d in negatives)
    return summary, details


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--tracking-uri", required=True)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    rows, gold, benchmark = load_dev(args.root)
    positives = sum(bool(gold[row["question_id"]]) for row in rows)
    print(f"DEV: {len(rows)} questions, {positives} answerable", flush=True)
    prepared = []
    for strategy in STRATEGIES:
        chunks, manifest = load_chunks(args.root, strategy, benchmark)
        index = BM25Index(chunks)
        prepared.append((index, manifest))
        print(
            f"{strategy}: {len(chunks)} chunks, {len(index.postings)} terms, "
            f"avgdl={index.avgdl:.2f}",
            flush=True,
        )
    if args.plan_only:
        return 0
    mlflow = importlib.import_module("mlflow")
    mlflow.set_tracking_uri(args.tracking_uri)
    mlflow.set_experiment("AgroRAG - Sparse Retrieval")
    for index, manifest in prepared:
        strategy = manifest["strategy"]
        summary, details = evaluate(index, rows, gold)
        with mlflow.start_run(run_name=f"bm25-{strategy}-dev") as run:
            params = {
                "strategy": strategy,
                "corpus_sha256": benchmark["corpus_sha256"],
                "catalog_sha256": benchmark["catalog_sha256"],
                "chunk_sha256": manifest["sha256"],
                "chunks": manifest["chunks"],
                "max_tokens": manifest["max_tokens"],
                "overlap": manifest["overlap"],
                "evaluation_version": VERSION,
                "split": "dev",
                "dev_sha256": benchmark["files_sha256"]["dev.jsonl"],
                "relevance": "literal_quote_or_target_cell",
                "search": "bm25_positive_idf",
                "tokenizer": TOKENIZER,
                "k1": K1,
                "b": B,
                "unique_query_terms": True,
                "k_values": ",".join(map(str, KS)),
                "zero_score_policy": "omit",
                "tie_break": "chunk_id_ascending",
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
