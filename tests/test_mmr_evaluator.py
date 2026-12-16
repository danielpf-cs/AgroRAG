"""Offline checks for MMR diversification and baseline preservation."""

import unittest
from typing import Any

import numpy as np

from agrorag.retrieval.dense_evaluator import quote_support
from agrorag.retrieval.mmr_evaluator import LAMBDAS, evaluate, mmr, prepare, selection_key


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


class MMRTests(unittest.TestCase):
    def test_baseline_and_diversity(self) -> None:
        ranked = [("a", 1.0), ("b", 0.9), ("c", 0.8)]
        sim = np.array([[1, 1, 0], [1, 1, 0], [0, 0, 1]])
        self.assertEqual([c for c, _ in mmr(ranked, sim, 1.0, 3)], ["a", "b", "c"])
        self.assertEqual([c for c, _ in mmr(ranked, sim, 0.5, 3)], ["a", "c", "b"])

    def test_empty_and_ties(self) -> None:
        self.assertEqual(mmr([], np.empty((0, 0)), 1, 5), [])
        ranked = [("b", 1.0), ("a", 1.0)]
        self.assertEqual([c for c, _ in mmr(ranked, np.eye(2), 1, 5)], ["b", "a"])
        with self.assertRaises(ValueError):
            mmr(ranked, np.eye(3), 0.5, 2)
        with self.assertRaises(ValueError):
            mmr(ranked, np.eye(2), 1.2, 2)

    def test_prepare_sparse_control(self) -> None:
        source = {
            "q": {
                "dense_candidates": [{"chunk_id": "a"}],
                "sparse_candidates": [{"chunk_id": "b"}],
            }
        }
        pools = prepare(source, {"a": [1.0, 0], "b": [0, 2.0]}, 0.0)
        self.assertEqual([cid for cid, _ in pools["q"][0]], ["b"])
        self.assertAlmostEqual(float(pools["q"][1][0, 0]), 1.0)

    def test_metrics_answerables_only(self) -> None:
        chunks = {"a": chunk("a", "mineral"), "b": chunk("b", "sal")}
        rows = [
            {"question_id": "q", "question_type": "factual", "answerable": True},
            {"question_id": "n", "question_type": "unanswerable", "answerable": False},
        ]
        gold = {"q": [quote_support("a", "mineral", "mineral")], "n": []}
        pools = {
            "q": ([("a", 1.0), ("b", 0.9)], np.eye(2)),
            "n": ([], np.empty((0, 0))),
        }
        summary, details = evaluate(rows, gold, chunks, pools, {"q": 1}, {"q": True}, 1)
        self.assertEqual(summary["recall_evidence_at_5"], 1)
        self.assertEqual(summary["precision_at_5"], 0.2)
        self.assertEqual(summary["unanswerable_count"], 1)
        self.assertNotIn("recall_evidence_at_5", details[1])

    def test_selection_keeps_baseline_on_equal_metrics(self) -> None:
        def trial(lam: float) -> dict[str, Any]:
            return {
                "params": {"dense_weight": 0.3, "mmr_lambda": lam},
                "metrics": {
                    "recall_evidence_at_5": 0.8,
                    "all_evidence_at_5": 0.7,
                    "mrr_at_5": 0.6,
                    "ndcg_at_5": 0.6,
                },
            }

        self.assertEqual(sorted([trial(0.5), trial(1)], key=selection_key)[0], trial(1))
        self.assertEqual(len(LAMBDAS), 7)
