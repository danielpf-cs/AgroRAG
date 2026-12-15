"""Test parsing orchestration without loading Docling models."""

import hashlib
import json
from pathlib import Path

import pytest

from agrorag.parsing.docling_parser import (
    PageRange,
    ParsedContent,
    process_document,
    resolve_document,
)


@pytest.fixture
def acquisition(tmp_path: Path) -> tuple[Path, Path, Path, str]:
    manifest = tmp_path / "sources.csv"
    manifest.write_text(
        "document_id,source_url,pdf_url,license_status,status\n"
        "DOC-002,https://example.org/source,https://example.org/file.pdf,approved,approved\n",
        encoding="utf-8",
    )
    runs = tmp_path / "runs"
    runs.mkdir()
    raw = tmp_path / "raw"
    raw.mkdir()
    body = b"%PDF-1.7\nexample"
    digest = hashlib.sha256(body).hexdigest()
    (raw / f"{digest}.pdf").write_bytes(body)
    (runs / "001.json").write_text(
        json.dumps(
            {
                "run_id": "001",
                "results": [
                    {
                        "document_id": "DOC-002",
                        "status": "duplicate_or_existing",
                        "source_url": "https://example.org/source",
                        "pdf_url": "https://example.org/file.pdf",
                        "sha256": digest,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    return manifest, runs, raw, digest


def fake_parse(path: Path, pages: PageRange | None) -> ParsedContent:
    assert path.exists()
    return ParsedContent({"texts": [{"text": "Nutrição"}]}, "# Nutrição\n", "test-version")


def test_resolve(acquisition: tuple[Path, Path, Path, str]) -> None:
    manifest, runs, raw, digest = acquisition
    source = resolve_document("DOC-002", manifest, runs, raw)
    assert source.sha256 == digest
    assert source.path == raw / f"{digest}.pdf"
    assert source.run_id == "001"


def test_reject_corrupt(acquisition: tuple[Path, Path, Path, str]) -> None:
    manifest, runs, raw, digest = acquisition
    (raw / f"{digest}.pdf").write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="integrity"):
        resolve_document("DOC-002", manifest, runs, raw)


def test_reject_unapproved(acquisition: tuple[Path, Path, Path, str]) -> None:
    manifest, runs, raw, _ = acquisition
    manifest.write_text(
        manifest.read_text(encoding="utf-8").replace("approved", "candidate"),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="not approved"):
        resolve_document("DOC-002", manifest, runs, raw)


def test_full_and_preview(acquisition: tuple[Path, Path, Path, str], tmp_path: Path) -> None:
    manifest, runs, raw, digest = acquisition
    source = resolve_document("DOC-002", manifest, runs, raw)
    output = tmp_path / "processed"
    preview = process_document(source, output, (8, 10), fake_parse)
    assert preview == output / "_previews" / "DOC-002" / "pages-8-10"
    assert not (output / "DOC-002").exists()
    full = process_document(source, output, convert=fake_parse)
    assert {item.name for item in full.iterdir()} == {
        "document.json",
        "document.md",
        "metadata.json",
    }
    metadata = json.loads((full / "metadata.json").read_text(encoding="utf-8"))
    assert metadata["source_sha256"] == digest
    assert metadata["scope"] == "full"
    assert metadata["page_range"] is None
    assert json.loads((preview / "metadata.json").read_text())["page_range"] == [8, 10]
    assert "Nutrição" in (full / "document.md").read_text(encoding="utf-8")


def test_refuse_overwrite(acquisition: tuple[Path, Path, Path, str], tmp_path: Path) -> None:
    manifest, runs, raw, _ = acquisition
    source = resolve_document("DOC-002", manifest, runs, raw)
    output = tmp_path / "processed"
    process_document(source, output, convert=fake_parse)
    with pytest.raises(FileExistsError):
        process_document(source, output, convert=fake_parse)


def test_failure_leaves_no_output(
    acquisition: tuple[Path, Path, Path, str], tmp_path: Path
) -> None:
    manifest, runs, raw, _ = acquisition
    source = resolve_document("DOC-002", manifest, runs, raw)

    def broken(path: Path, pages: PageRange | None) -> ParsedContent:
        raise RuntimeError("conversion failed")

    output = tmp_path / "processed"
    with pytest.raises(RuntimeError, match="conversion failed"):
        process_document(source, output, convert=broken)
    assert not (output / "DOC-002").exists()
