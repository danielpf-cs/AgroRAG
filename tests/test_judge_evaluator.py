"""Offline tests of benchmark outcomes and attribution diagnostics."""

import json
import unittest
from typing import Any

from agrorag.generation.judge_evaluator import Judgment, aggregate, judge_payload, outcome


def verdict(sufficient: bool = True, quality: bool = True) -> Judgment:
    return Judgment(
        context_sufficient=sufficient,
        correct=quality,
        complete=quality,
        grounded=quality,
        reference_conflict=False,
        justification="test",
    )


def record(answerable: bool, answered: bool, valid: bool = True) -> dict[str, Any]:
    return {
        "answerable": answerable,
        "structurally_valid": valid,
        "answer": {"status": "answered" if answered else "insufficient_evidence"},
        "question": "Q?",
        "context": [],
        "gold_context_all": answerable,
    }


class JudgeTests(unittest.TestCase):
    def test_strict_answer_pass(self) -> None:
        self.assertTrue(outcome(record(True, True), verdict())["strict_pass"])
        self.assertFalse(outcome(record(True, True, False), verdict())["strict_pass"])
        self.assertFalse(outcome(record(True, True), verdict(quality=False))["strict_pass"])

    def test_abstention_distinguishes_context_and_benchmark(self) -> None:
        result = outcome(record(True, False), verdict(False, False))
        self.assertEqual(result["diagnosis"], "context_shortfall")
        self.assertTrue(result["context_appropriate_abstention"])
        self.assertFalse(result["strict_pass"])
        result = outcome(record(True, False), verdict(True, False))
        self.assertEqual(result["diagnosis"], "avoidable_abstention")

    def test_negative_answer_and_reference_conflict(self) -> None:
        result = outcome(record(False, True), verdict())
        self.assertFalse(result["strict_pass"])
        self.assertTrue(result["benchmark_context_conflict"])
        self.assertTrue(outcome(record(False, False), verdict(False, False))["strict_pass"])

    def test_metric_denominators(self) -> None:
        inputs = [
            (record(True, True), verdict()),
            (record(True, False), verdict(False, False)),
            (record(False, False), verdict(False, False)),
        ]
        rows = [{**r, **j.model_dump(), **outcome(r, j)} for r, j in inputs]
        result = aggregate(rows)
        self.assertAlmostEqual(result["strict_pass_rate"], 2 / 3)
        self.assertEqual(result["answerable_pass_rate"], 0.5)
        self.assertEqual(result["unanswerable_abstention_rate"], 1.0)
        self.assertEqual(result["grounding_given_answer"], 1.0)

    def test_payload_contains_reference_not_diagnostic_labels(self) -> None:
        payload = json.loads(judge_payload(record(True, True), "Reference"))
        self.assertEqual(payload["reference_answer"], "Reference")
        self.assertNotIn("gold_context_all", payload)
        self.assertNotIn("structurally_valid", payload)
