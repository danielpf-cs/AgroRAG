"""Offline tests of source replay, cross-encoder ranking and DEV metrics."""

import unittest
from typing import Any

from agrorag.retrieval.dense_evaluator import quote_support
from agrorag.retrieval.rerank_evaluator import evaluate, rerank, selection_key, source_pools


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


class RerankTests(unittest.TestCase):
    def test_baseline_and_rerank(self) -> None:
        pool = [("a", 0.5), ("b", 0.4), ("c", 0.3)]
        scores = {"a": -3.0, "b": 1.0, "c": 1.0}
        self.assertEqual(rerank(pool, {}, 0), pool)
        self.assertEqual(rerank(pool, scores, 20), [("b", 1.0), ("c", 1.0), ("a", -3.0)])
        self.assertEqual(rerank([], {}, 50), [])

    def test_depth_and_missing_scores(self) -> None:
        pool = [(str(i), float(100 - i)) for i in range(50)]
        scores = {cid: float(cid) for cid, _ in pool}
        self.assertEqual(rerank(pool, scores, 20)[0][0], "19")
        self.assertEqual(rerank(pool, scores, 50)[0][0], "49")
        with self.assertRaises(ValueError):
            rerank(pool, {}, 20)
        with self.assertRaises(ValueError):
            rerank(pool, scores, 9)

    def test_sparse_control(self) -> None:
        source = {
            "q": {
                "dense_candidates": [{"chunk_id": "a"}],
                "sparse_candidates": [{"chunk_id": "b"}],
            },
        }
        self.assertEqual(source_pools(source, 0.0)["q"][0][0], "b")
        self.assertEqual(len(source_pools(source, 0.3)["q"]), 2)

    def test_metrics_answerables_only(self) -> None:
        chunks = {"a": chunk("a", "mineral"), "b": chunk("b", "sal")}
        rows = [
            {"question_id": "q", "question_type": "factual", "answerable": True},
            {"question_id": "n", "question_type": "unanswerable", "answerable": False},
        ]
        gold = {"q": [quote_support("a", "mineral", "mineral")], "n": []}
        pools = {"q": [("b", 0.5), ("a", 0.4)], "n": []}
        scores = {"q": {"a": 2.0, "b": 0.5}, "n": {}}
        base, _ = evaluate(rows, gold, chunks, pools, scores, {"q": 1}, {"q": True}, 0)
        result, details = evaluate(
            rows,
            gold,
            chunks,
            pools,
            scores,
            {"q": 1},
            {"q": True},
            20,
        )
        self.assertEqual(base["mrr_at_5"], 0.5)
        self.assertEqual(result["mrr_at_5"], 1.0)
        self.assertEqual(result["unanswerable_count"], 1.0)
        self.assertNotIn("recall_evidence_at_5", details[1])

    def test_selection_prefers_less_work_on_tie(self) -> None:
        def trial(depth: int) -> dict[str, Any]:
            return {
                "params": {"dense_weight": 0.3, "rerank_depth": depth},
                "metrics": {
                    "recall_evidence_at_5": 0.8,
                    "all_evidence_at_5": 0.7,
                    "mrr_at_5": 0.6,
                    "ndcg_at_5": 0.6,
                },
            }

        self.assertEqual(sorted([trial(50), trial(0)], key=selection_key)[0], trial(0))
