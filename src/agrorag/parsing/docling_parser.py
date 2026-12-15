"""Convert approved, downloaded PDFs into traceable Docling artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from agrorag.ingestion.downloader import read_manifest

LOGGER = logging.getLogger(__name__)
PageRange = tuple[int, int]


@dataclass(frozen=True)
class DownloadedDocument:
    document_id: str
    source_url: str
    pdf_url: str
    sha256: str
    path: Path
    run_id: str


@dataclass(frozen=True)
class ParsedContent:
    document: dict[str, Any]
    markdown: str
    parser_version: str


def resolve_document(
    document_id: str, manifest: Path, runs_dir: Path, raw_dir: Path
) -> DownloadedDocument:
    """Resolve the latest successful acquisition for an approved source."""
    source = next(
        (item for item in read_manifest(manifest) if item.document_id == document_id),
        None,
    )
    if source is None:
        raise ValueError(f"Unknown document: {document_id}")
    if source.status != "approved" or source.license_status != "approved":
        raise ValueError(f"Source not approved: {document_id}")

    for report_path in sorted(runs_dir.glob("*.json"), reverse=True):
        report = json.loads(report_path.read_text(encoding="utf-8"))
        for item in report["results"]:
            if item["document_id"] != document_id:
                continue
            if item["status"] not in {"downloaded", "duplicate_or_existing"}:
                continue
            if item["pdf_url"] != source.pdf_url or item["source_url"] != source.source_url:
                continue
            digest = item["sha256"]
            if not re.fullmatch(r"[0-9a-f]{64}", digest):
                raise ValueError("Invalid SHA-256 in ingestion report")
            path = raw_dir / f"{digest}.pdf"
            with path.open("rb") as stream:
                actual = hashlib.file_digest(stream, "sha256").hexdigest()
            if actual != digest:
                raise ValueError(f"PDF integrity check failed: {path}")
            return DownloadedDocument(
                document_id, source.source_url, source.pdf_url, digest, path, report["run_id"]
            )
    raise ValueError(f"No successful acquisition found: {document_id}")


def parse_pdf(path: Path, pages: PageRange | None) -> ParsedContent:
    """Load Docling only when conversion is required."""
    from docling.document_converter import DocumentConverter

    converter = DocumentConverter()
    result = converter.convert(path) if pages is None else converter.convert(path, page_range=pages)
    if result.status.value != "success":
        raise RuntimeError(f"Docling conversion status: {result.status.value}")
    document = result.document
    return ParsedContent(
        document.export_to_dict(), document.export_to_markdown(), version("docling")
    )


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def process_document(
    source: DownloadedDocument,
    output_dir: Path,
    pages: PageRange | None = None,
    convert: Callable[[Path, PageRange | None], ParsedContent] = parse_pdf,
) -> Path:
    """Publish complete outputs only after successful conversion."""
    if pages is not None:
        start, end = pages
        if start < 1 or end < start:
            raise ValueError("Expected page range: 1 <= start <= end")
        destination = output_dir / "_previews" / source.document_id / f"pages-{start}-{end}"
    else:
        destination = output_dir / source.document_id

    if destination.exists():
        raise FileExistsError(f"Output already exists: {destination}")

    started = time.perf_counter()
    content = convert(source.path, pages)
    elapsed = time.perf_counter() - started
    if not content.markdown.strip():
        raise ValueError("Docling returned empty Markdown")

    metadata: dict[str, Any] = {
        "schema_version": 1,
        "document_id": source.document_id,
        "source_url": source.source_url,
        "pdf_url": source.pdf_url,
        "source_sha256": source.sha256,
        "ingestion_run_id": source.run_id,
        "parser": "docling",
        "parser_version": content.parser_version,
        "scope": "full" if pages is None else "preview",
        "page_range": pages,
        "status": "success",
        "parsed_at": datetime.now(UTC).isoformat(),
        "duration_seconds": round(elapsed, 3),
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temporary:
        staged = Path(temporary) / "artifacts"
        staged.mkdir()
        write_json(staged / "document.json", content.document)
        (staged / "document.md").write_text(content.markdown, encoding="utf-8")
        write_json(staged / "metadata.json", metadata)
        if destination.exists():
            raise FileExistsError(f"Output already exists: {destination}")
        staged.rename(destination)
    return destination


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--id", required=True, dest="document_id")
    parser.add_argument("--pages", type=int, nargs=2, metavar=("START", "END"))
    parser.add_argument("--manifest", type=Path, default=Path("data/manifests/sources.csv"))
    parser.add_argument("--runs-dir", type=Path, default=Path("data/manifests/runs"))
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    pages = (args.pages[0], args.pages[1]) if args.pages else None
    try:
        source = resolve_document(args.document_id, args.manifest, args.runs_dir, args.raw_dir)
        LOGGER.info("Parsing %s (pages=%s)", source.document_id, pages or "all")
        destination = process_document(source, args.output_dir, pages)
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        LOGGER.error("%s", error)
        return 1
    LOGGER.info("Saved artifacts: %s", destination)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
