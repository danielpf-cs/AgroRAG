"""Tests for BM25 scoring, deterministic ranking and shared relevance metrics."""

import math
import unittest
from typing import Any

from agrorag.retrieval.dense_evaluator import quote_support
from agrorag.retrieval.sparse_evaluator import BM25Index, evaluate, tokenize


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


class SparseTests(unittest.TestCase):
    def test_portuguese_and_decimals(self) -> None:
        self.assertEqual(
            tokenize("NUTRIÇÃO, fósforo! PIDA 2,8 % MS; 3.5; B12"),
            ["nutricao", "fosforo", "pida", "2,8", "ms", "3.5", "b12"],
        )

    def test_formula(self) -> None:
        index = BM25Index([chunk("a", "mineral"), chunk("b", "mineral sal sal")])
        scores = dict(index.rank("mineral", 2))
        expected = math.log1p(0.5 / 2.5) * 2.2 / (1 + 1.2 * (0.25 + 0.75 / 2))
        self.assertAlmostEqual(scores["a"], expected)
        self.assertGreater(scores["a"], scores["b"])

    def test_rare_terms(self) -> None:
        index = BM25Index(
            [
                chunk("a", "sal monensina"),
                chunk("b", "sal calcio"),
                chunk("c", "sal fosforo"),
            ]
        )
        self.assertGreater(index.idf["monensina"], index.idf["sal"])
        self.assertEqual(index.rank("sal monensina", 3)[0][0], "a")

    def test_ties_and_duplicate_query_words(self) -> None:
        index = BM25Index([chunk("b", "sal"), chunk("a", "sal")])
        self.assertEqual(index.rank("sal", 2), index.rank("SAL sal", 2))
        self.assertEqual([cid for cid, _ in index.rank("sal", 2)], ["a", "b"])
        self.assertEqual(len(index.rank("sal", 1)), 1)

    def test_no_matches(self) -> None:
        index = BM25Index([chunk("a", "sal")])
        self.assertEqual(index.rank("xyz", 20), [])
        self.assertEqual(index.rank("!", 20), [])

    def test_invalid_index(self) -> None:
        with self.assertRaises(ValueError):
            BM25Index([])
        with self.assertRaises(ValueError):
            BM25Index([chunk("a", "sal"), chunk("a", "mineral")])
        with self.assertRaises(ValueError):
            BM25Index([chunk("a", "!")])
        with self.assertRaises(ValueError):
            BM25Index([chunk("a", "sal")], b=2)

    def test_metrics_use_same_denominator_and_exclude_negatives(self) -> None:
        index = BM25Index(
            [
                chunk("a", "suplemento mineral"),
                chunk("b", "pasto"),
            ]
        )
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
        gold = {"q1": [quote_support("a", "suplemento mineral", "mineral")], "q2": []}
        summary, details = evaluate(index, rows, gold)
        self.assertEqual(summary["precision_at_5"], 0.2)
        self.assertEqual(summary["recall_evidence_at_5"], 1)
        self.assertEqual(summary["all_evidence_at_5"], 1)
        self.assertEqual(summary["queries_without_matches"], 1)
        self.assertEqual(summary["unanswerable_count"], 1)
        self.assertEqual(details[1]["ranked"], [])
        self.assertNotIn("recall_evidence_at_5", details[1])

    def test_answerable_query_without_matches(self) -> None:
        index = BM25Index([chunk("a", "sal")])
        rows = [
            {"question_id": "q", "question": "xyz", "question_type": "factual", "answerable": True},
        ]
        summary, _ = evaluate(index, rows, {"q": [quote_support("a", "sal", "sal")]})
        self.assertEqual(summary["recall_evidence_at_5"], 0)
        self.assertEqual(summary["oracle_all_evidence"], 1)


if __name__ == "__main__":
    unittest.main()
