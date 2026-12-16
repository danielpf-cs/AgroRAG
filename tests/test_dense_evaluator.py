"""Offline tests for quote/cell relevance and ranked retrieval metrics."""

import unittest

from agrorag.retrieval.dense_evaluator import (
    Support,
    metrics,
    quote_support,
    relevant,
    supported,
)


def chunk(eid: str, start: int, end: int, cells: list[dict[str, int]] | None = None) -> dict:
    return {
        "evidence_spans": [
            {
                "evidence_id": eid,
                "start": start,
                "end": end,
                "table_cells": cells or [],
            }
        ]
    }


class RelevanceTests(unittest.TestCase):
    def test_id_alone_not_relevant(self) -> None:
        gold = quote_support("a", "prefix useful answer suffix", "useful answer")
        self.assertFalse(relevant(chunk("a", 0, 6), [gold]))
        self.assertTrue(relevant(chunk("a", 7, 20), [gold]))

    def test_whitespace_and_split_quote(self) -> None:
        gold = quote_support("a", " x  foo\n  bar  y ", "foo bar")
        first = chunk("a", 4, 7)
        second = chunk("a", 10, 13)
        self.assertFalse(supported(gold, [first]))
        self.assertTrue(supported(gold, [first, second]))
        result = metrics([first, second], [gold], 0, 2)
        self.assertEqual(result["recall_evidence"], 1)
        self.assertEqual(result["precision"], 0)
        self.assertEqual(result["mrr"], 0)

    def test_repeated_quote(self) -> None:
        gold = quote_support("a", "abc xyz abc", "abc")
        self.assertTrue(supported(gold, [chunk("a", 8, 11)]))
        self.assertFalse(supported(gold, [chunk("a", 0, 2), chunk("a", 10, 11)]))

    def test_table_target(self) -> None:
        gold = Support("table", cell=(3, 2))
        self.assertFalse(supported(gold, [chunk("table", 0, 100, [{"row": 3, "col": 1}])]))
        self.assertTrue(supported(gold, [chunk("table", 0, 100, [{"row": 3, "col": 2}])]))

    def test_multi_and_rank_metrics(self) -> None:
        first = quote_support("a", "abc", "abc")
        second = quote_support("b", "xyz", "xyz")
        ranked = [chunk("z", 0, 5), chunk("a", 0, 3), chunk("b", 0, 3)]
        one = metrics(ranked, [first, second], 2, 1)
        two = metrics(ranked, [first, second], 2, 2)
        three = metrics(ranked, [first, second], 2, 3)
        self.assertEqual(one["hit_evidence"], 0)
        self.assertEqual(two["recall_evidence"], 0.5)
        self.assertEqual(two["mrr"], 0.5)
        self.assertEqual(three["all_evidence"], 1)
        self.assertAlmostEqual(three["precision"], 2 / 3)
        self.assertLess(three["ndcg"], 1)

    def test_bad_quote(self) -> None:
        with self.assertRaises(ValueError):
            quote_support("a", "abc", "abd")


if __name__ == "__main__":
    unittest.main()
