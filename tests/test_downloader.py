"""Unit tests for ingestion; downloads are simulated, never sent over the network."""

import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from agrorag.ingestion.downloader import Source, ingest, read_manifest, validate_url

PDF = b"%PDF-1.4\nmock payload\n%%EOF\n"
APPROVED = Source(
    document_id="DOC-001",
    source_url="https://www.infoteca.cnptia.embrapa.br/handle/doc/1",
    pdf_url="https://www.infoteca.cnptia.embrapa.br/example.pdf",
    status="approved",
    license_status="approved",
)


def no_network(_: str) -> bytes:
    raise AssertionError("Network must not be called")


class TestIngestion(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.path = Path(self.temporary.name)

    def test_pending_source_is_skipped(self) -> None:
        source = replace(APPROVED, license_status="pending_review")
        self.assertEqual(ingest(source, self.path, fetch=no_network).status, "skipped_review")

    def test_dry_run(self) -> None:
        result = ingest(APPROVED, self.path, dry_run=True, fetch=no_network)
        self.assertEqual(result.status, "ready")
        self.assertEqual(list(self.path.iterdir()), [])

    def test_missing_pdf_url(self) -> None:
        source = replace(APPROVED, pdf_url="")
        self.assertEqual(ingest(source, self.path, fetch=no_network).status, "missing_pdf_url")

    def test_html_not_saved(self) -> None:
        result = ingest(APPROVED, self.path, fetch=lambda _: b"<html>Not a PDF</html>")
        self.assertEqual(result.status, "failed")
        self.assertEqual(list(self.path.iterdir()), [])

    def test_download_and_deduplicate(self) -> None:
        first = ingest(APPROVED, self.path, fetch=lambda _: PDF)
        second = ingest(replace(APPROVED, document_id="DOC-002"), self.path, fetch=lambda _: PDF)
        self.assertEqual(first.status, "downloaded")
        self.assertEqual(second.status, "duplicate_or_existing")
        self.assertEqual(first.sha256, second.sha256)
        self.assertEqual(Path(first.local_path).read_bytes(), PDF)
        self.assertEqual(len(list(self.path.glob("*.pdf"))), 1)

    def test_unsafe_url(self) -> None:
        with self.assertRaises(ValueError):
            validate_url("http://localhost/private")

    def test_duplicate_ids_rejected(self) -> None:
        manifest = self.path / "sources.csv"
        manifest.write_text(
            "document_id,status,license_status,pdf_url,source_url\n"
            "DOC-001,candidate,pending_review,,https://example.org\n"
            "DOC-001,candidate,pending_review,,https://example.org\n",
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "duplicate"):
            read_manifest(manifest)
