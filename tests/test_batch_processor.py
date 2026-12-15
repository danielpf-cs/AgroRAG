"""Tests for checkpointing and batch scheduling without Docling."""

import json
import tempfile
import unittest
from pathlib import Path

from agrorag.parsing.batch_processor import page_ranges, run_batches
from agrorag.parsing.docling_parser import DownloadedDocument, PageRange


class TestBatchProcessor(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.output = Path(self.temporary.name)
        self.source = DownloadedDocument(
            "DOC-002",
            "https://example.org",
            "https://example.org/pdf",
            "a" * 64,
            self.output / "input.pdf",
            "test-run",
        )
        self.calls: list[PageRange] = []

    def fake_convert(self, pages: PageRange, staging: Path) -> Path:
        self.calls.append(pages)
        target = staging / "artifacts"
        target.mkdir()
        (target / "document.json").write_text("{}", encoding="utf-8")
        (target / "document.md").write_text("Text", encoding="utf-8")
        (target / "metadata.json").write_text(
            json.dumps(
                {
                    "document_id": self.source.document_id,
                    "source_sha256": self.source.sha256,
                    "parser": "docling",
                    "parser_version": "test",
                    "scope": "preview",
                    "page_range": list(pages),
                    "status": "success",
                }
            ),
            encoding="utf-8",
        )
        return target

    def test_ranges(self) -> None:
        self.assertEqual(page_ranges(8, 3), [(1, 3), (4, 6), (7, 8)])
        with self.assertRaises(ValueError):
            page_ranges(8, 0)

    def test_resume(self) -> None:
        run_batches(
            self.source,
            self.output,
            "test",
            8,
            3,
            self.fake_convert,
            max_batches=1,
            memory=lambda: 4096,
        )
        root = run_batches(
            self.source, self.output, "test", 8, 3, self.fake_convert, memory=lambda: 4096
        )
        self.assertEqual(self.calls, [(1, 3), (4, 6), (7, 8)])
        self.assertEqual(len(list(root.glob("pages-*"))), 3)

    def test_low_memory(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "available"):
            run_batches(
                self.source, self.output, "test", 8, 3, self.fake_convert, memory=lambda: 1024
            )
        self.assertEqual(self.calls, [])

    def test_failed_batch_can_resume(self) -> None:
        def fail_second(pages: PageRange, staging: Path) -> Path:
            if pages == (4, 6):
                raise RuntimeError("conversion failed")
            return self.fake_convert(pages, staging)

        with self.assertRaisesRegex(RuntimeError, "conversion failed"):
            run_batches(self.source, self.output, "test", 8, 3, fail_second, memory=lambda: 4096)
        run_batches(self.source, self.output, "test", 8, 3, self.fake_convert, memory=lambda: 4096)
        self.assertEqual(self.calls, [(1, 3), (4, 6), (7, 8)])

    def test_corrupt_checkpoint_is_rejected(self) -> None:
        root = run_batches(
            self.source,
            self.output,
            "test",
            8,
            3,
            self.fake_convert,
            max_batches=1,
            memory=lambda: 4096,
        )
        (root / "pages-00001-00003" / "metadata.json").write_text("{}", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Checkpoint mismatch"):
            run_batches(
                self.source, self.output, "test", 8, 3, self.fake_convert, memory=lambda: 4096
            )
        self.assertEqual(self.calls, [(1, 3)])
