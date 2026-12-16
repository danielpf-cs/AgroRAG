"""Offline verification of the negative question audit."""

import tempfile
import unittest
from pathlib import Path

from agrorag.evaluation.unanswerable_dataset_builder import (
    CANDIDATES,
    Audit,
    Finding,
    choose,
    compact_rows,
    make_shards,
    run_audits,
    validate_audit,
)


def fixture() -> list[dict[str, object]]:
    return [
        {
            "evidence_id": "a",
            "document_id": "DOC-002",
            "pages": [1],
            "label": "text",
            "text": "Texto de teste.",
            "type": "texts",
        },
        {
            "evidence_id": "b",
            "document_id": "DOC-002",
            "pages": [2],
            "label": "table",
            "type": "tables",
            "table_data": {
                "table_cells": [
                    {
                        "start_row_offset_idx": 0,
                        "end_row_offset_idx": 1,
                        "start_col_offset_idx": 0,
                        "end_col_offset_idx": 1,
                        "text": "Valor de teste",
                    }
                ]
            },
        },
    ]


def findings() -> Audit:
    return Audit(
        findings=[
            Finding(question_id=qid, status="none", evidence_ids=[], reason="Synthetic")
            for qid in CANDIDATES
        ]
    )


class TestNegativeAudit(unittest.TestCase):
    def test_catalog_preserves_table_and_text(self) -> None:
        rows = compact_rows(fixture())
        self.assertEqual(rows[0]["text"], "Texto de teste.")
        self.assertEqual(rows[1]["cells"], [[0, 1, 0, 1, "Valor de teste"]])

    def test_shards_preserve_all_items(self) -> None:
        rows = compact_rows(fixture())
        shards = make_shards(rows, 200)
        self.assertEqual([row for shard in shards for row in shard], rows)
        self.assertEqual(len(shards), 2)

    def test_no_incomplete_audit(self) -> None:
        audit = findings()
        audit.findings.pop()
        with self.assertRaises(ValueError):
            validate_audit(audit, compact_rows(fixture()))

    def test_potential_blocks_candidate(self) -> None:
        audit = findings()
        audit.findings[0].status = "potential"
        audit.findings[0].evidence_ids = ["a"]
        validate_audit(audit, compact_rows(fixture()))
        selected = choose([findings(), audit])
        self.assertNotIn("market-1", selected)
        self.assertIn("market-2", selected)
        self.assertEqual(len(selected), 5)

    def test_resume_without_api(self) -> None:
        calls = 0

        def backend(rows: list[dict[str, object]]) -> tuple[Audit, str]:
            nonlocal calls
            calls += 1
            return findings(), "test"

        shards = make_shards(compact_rows(fixture()), 200)
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            first = run_audits(shards, out, "corpus", "catalog", backend)
            second = run_audits(shards, out, "corpus", "catalog", backend)
            self.assertEqual(first, second)
            self.assertEqual(calls, len(shards))

    def test_unknown_evidence_rejected(self) -> None:
        audit = findings()
        audit.findings[0].status = "complete"
        audit.findings[0].evidence_ids = ["unknown"]
        with self.assertRaises(ValueError):
            validate_audit(audit, compact_rows(fixture()))


if __name__ == "__main__":
    unittest.main()
