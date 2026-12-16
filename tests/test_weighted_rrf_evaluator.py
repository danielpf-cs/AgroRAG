"""Offline tests for weighted RRF replay and DEV-only tuning rules."""

import unittest
from typing import Any

from agrorag.retrieval.dense_evaluator import quote_support
from agrorag.retrieval.weighted_rrf_evaluator import (
    WEIGHTS,
    candidate_ids,
    evaluate_weight,
    selection_key,
)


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


class WeightedTests(unittest.TestCase):
    def test_grid(self) -> None:
        self.assertEqual(len(WEIGHTS), 11)
        self.assertEqual(WEIGHTS[0], 0)
        self.assertEqual(WEIGHTS[-1], 1)
        self.assertIn(0.5, WEIGHTS)

    def test_candidate_validation(self) -> None:
        self.assertEqual(
            candidate_ids([{"chunk_id": "a", "score": 1}], {"a", "b"}, dense=False),
            ["a"],
        )
        with self.assertRaises(ValueError):
            candidate_ids([{"chunk_id": "a", "score": 0}], {"a"}, dense=False)
        with self.assertRaises(ValueError):
            candidate_ids([{"chunk_id": "z", "score": 1}], {"a"}, dense=False)
        with self.assertRaises(ValueError):
            candidate_ids([], {"a"}, dense=True)

    def test_weight_endpoints_and_negatives(self) -> None:
        chunks = {
            cid: chunk(cid, text)
            for cid, text in [
                ("a", "mineral"),
                ("b", "sal"),
            ]
        }
        rows = [
            {"question_id": "q1", "question_type": "factual", "answerable": True},
            {"question_id": "q2", "question_type": "unanswerable", "answerable": False},
        ]
        gold = {"q1": [quote_support("a", "mineral", "mineral")], "q2": []}
        candidates = {
            qid: {
                "dense_candidates": [{"chunk_id": "b"}],
                "sparse_candidates": [{"chunk_id": "a"}],
            }
            for qid in gold
        }
        sparse, details = evaluate_weight(
            rows,
            gold,
            chunks,
            candidates,
            {"q1": 1},
            {"q1": True},
            0,
        )
        dense, _ = evaluate_weight(
            rows,
            gold,
            chunks,
            candidates,
            {"q1": 1},
            {"q1": True},
            1,
        )
        self.assertEqual(sparse["recall_evidence_at_5"], 1)
        self.assertEqual(sparse["precision_at_5"], 0.2)
        self.assertEqual(dense["recall_evidence_at_5"], 0)
        self.assertEqual(sparse["unanswerable_count"], 1)
        self.assertNotIn("recall_evidence_at_5", details[1])

    def test_selection_uses_recall_first(self) -> None:
        def result(recall: float, mrr: float, weight: float) -> dict[str, Any]:
            return {
                "params": {"dense_weight": weight, "strategy": "fixed"},
                "metrics": {
                    "recall_evidence_at_5": recall,
                    "all_evidence_at_5": recall,
                    "mrr_at_5": mrr,
                    "ndcg_at_5": mrr,
                },
            }

        best = result(0.9, 0.5, 0.2)
        worse = result(0.8, 0.9, 0.1)
        tied = result(0.9, 0.5, 0.3)
        self.assertEqual(sorted([worse, tied, best], key=selection_key)[0], best)


if __name__ == "__main__":
    unittest.main()
