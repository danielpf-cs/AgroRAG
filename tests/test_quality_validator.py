"""Synthetic fixtures for the Docling quality gate."""

import json
import tempfile
import unittest
from pathlib import Path

from agrorag.parsing.quality_validator import validate_document


class TestQualityValidator(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.batch = self.root / "pages-00001-00002"
        self.batch.mkdir()
        meta = {
            "document_id": "DOC-002",
            "page_range": [1, 2],
            "status": "success",
            "parser": "docling",
            "source_sha256": "a" * 64,
            "parser_version": "test",
        }
        (self.batch / "metadata.json").write_text(json.dumps(meta), encoding="utf-8")
        (self.batch / "document.md").write_text("# Heading\nText", encoding="utf-8")
        self.doc = {
            "schema_name": "DoclingDocument",
            "pages": {"1": {}, "2": {}},
            "texts": [
                {"label": "title", "text": "Title", "prov": [{"page_no": 1}]},
                {"label": "text", "text": "Paragraph", "prov": [{"page_no": 2}]},
            ],
            "tables": [],
            "pictures": [],
        }
        self.save()

    def save(self) -> None:
        (self.batch / "document.json").write_text(json.dumps(self.doc), encoding="utf-8")

    def test_pass(self) -> None:
        report = validate_document(self.root, "DOC-002", 2, 2, min_chars=1)
        self.assertEqual(report["status"], "passed")
        self.assertEqual(report["page_coverage"], 1.0)

    def test_missing_page(self) -> None:
        self.doc["pages"] = {"1": {}}
        self.save()
        report = validate_document(self.root, "DOC-002", 2, 2)
        self.assertEqual(report["status"], "failed")
        self.assertEqual(report["missing_pages"], [2])

    def test_missing_batch(self) -> None:
        report = validate_document(self.root, "DOC-002", 4, 2)
        self.assertEqual(report["missing_pages"], [3, 4])
        self.assertEqual(report["valid_batches"], 1)

    def test_low_density_review(self) -> None:
        report = validate_document(self.root, "DOC-002", 2, 2, min_chars=100)
        self.assertEqual(report["status"], "review_required")
        self.assertEqual(report["low_text_pages"], [1, 2])

    def test_bad_provenance(self) -> None:
        self.doc["texts"] = [{"label": "text", "text": "Text", "prov": [{"page_no": 99}]}]
        self.save()
        report = validate_document(self.root, "DOC-002", 2, 2)
        self.assertEqual(report["status"], "failed")

    def test_corrupt_json(self) -> None:
        (self.batch / "document.json").write_text("{", encoding="utf-8")
        report = validate_document(self.root, "DOC-002", 2, 2)
        self.assertEqual(report["status"], "failed")
