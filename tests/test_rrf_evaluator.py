"""Offline fusion, cache and benchmark regression tests."""

import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

from agrorag.retrieval.chunking_engine import compact, digest
from agrorag.retrieval.dense_evaluator import quote_support
from agrorag.retrieval.embedding_engine import DIMENSIONS, MODEL
from agrorag.retrieval.rrf_evaluator import evaluate, load_cached_queries, rrf
from agrorag.retrieval.sparse_evaluator import BM25Index


def chunk(cid: str, text: str) -> dict[str, Any]:
    return {
        "chunk_id": cid,
        "text": text,
        "evidence_spans": [
            {
                "evidence_id": cid,
                "start": 0,
                "end": len(text),
                "table_cells": [],
            }
        ],
    }


class RRFTests(unittest.TestCase):
    def test_formula_and_overlap(self) -> None:
        result = rrf(["a", "b", "c"], ["b", "d"])
        self.assertEqual(result[0][0], "b")
        self.assertAlmostEqual(result[0][1], 1 / 62 + 1 / 61)
        self.assertEqual(len({cid for cid, _ in result}), 4)

    def test_disjoint_rankings_and_ties(self) -> None:
        self.assertEqual(
            [cid for cid, _ in rrf(["z", "b"], ["a", "c"])],
            ["a", "z", "b", "c"],
        )

    def test_missing_ranks_and_zero_weights(self) -> None:
        self.assertEqual(rrf([], ["a"]), [("a", 1 / 61)])
        self.assertEqual(rrf(["a"], ["b"], dense_weight=0), [("b", 1 / 61)])
        self.assertEqual(rrf([], []), [])

    def test_invalid_input(self) -> None:
        with self.assertRaises(ValueError):
            rrf(["a", "a"], ["b"])
        with self.assertRaises(ValueError):
            rrf(["a"], ["b"], rank_constant=0)
        with self.assertRaises(ValueError):
            rrf(["a"], ["b"], dense_weight=-1)
        with self.assertRaises(ValueError):
            rrf(["a"], ["b"], dense_weight=0, sparse_weight=0)

    def test_cache_validation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = [{"question_id": "q", "question": "mineral"}]
            with self.assertRaises(ValueError):
                load_cached_queries(root, rows)
            cache = root / "retrieval/query_cache" / f"{MODEL}-{DIMENSIONS}"
            cache.mkdir(parents=True)
            vector = [1.0] + [0.0] * (DIMENSIONS - 1)
            key = digest("mineral")
            record = {
                "key": key,
                "model": MODEL,
                "dimensions": DIMENSIONS,
                "embedding": vector,
                "vector_sha256": digest(compact(vector)),
            }
            path = cache / f"{key}.json"
            path.write_text(compact(record), encoding="utf-8")
            self.assertEqual(load_cached_queries(root, rows)["q"], vector)
            record["vector_sha256"] = "invalid"
            path.write_text(compact(record), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_cached_queries(root, rows)

    def test_shared_evaluator_and_candidate_provenance(self) -> None:
        index = BM25Index([chunk("a", "mineral"), chunk("b", "sal")])
        rows = [
            {
                "question_id": "q1",
                "question": "mineral",
                "question_type": "factual",
                "answerable": True,
            },
            {
                "question_id": "q2",
                "question": "xyz",
                "question_type": "unanswerable",
                "answerable": False,
            },
        ]
        gold = {"q1": [quote_support("a", "mineral", "mineral")], "q2": []}
        with patch(
            "agrorag.retrieval.rrf_evaluator.dense_rank",
            return_value=[("b", 0.9), ("a", 0.8)],
        ):
            summary, details = evaluate(
                None,
                {"collection": "mock"},
                {},
                index,
                rows,
                gold,
                {"q1": [1.0], "q2": [1.0]},
            )
        self.assertEqual(summary["recall_evidence_at_1"], 1)
        self.assertEqual(summary["precision_at_5"], 0.2)
        self.assertEqual(summary["mrr_at_5"], 1)
        self.assertEqual(summary["unanswerable_count"], 1)
        self.assertEqual(details[0]["ranked"][0]["dense_rank"], 2)
        self.assertEqual(details[0]["ranked"][0]["sparse_rank"], 1)
        self.assertNotIn("recall_evidence_at_5", details[1])


if __name__ == "__main__":
    unittest.main()
