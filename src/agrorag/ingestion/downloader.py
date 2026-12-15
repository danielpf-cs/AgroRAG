"""Download approved corpus PDFs and write a reproducible ingestion report."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import re
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener
from uuid import uuid4

LOGGER = logging.getLogger(__name__)
ALLOWED_HOSTS = {
    "infoteca.cnptia.embrapa.br",
    "www.infoteca.cnptia.embrapa.br",
    "alice.cnptia.embrapa.br",
    "www.alice.cnptia.embrapa.br",
    "editorascienza.com.br",
    "www.editorascienza.com.br",
    "scielo.br",
    "www.scielo.br",
    "new.scielo.br",
    "repositorio.bc.ufg.br",
}
REQUIRED_FIELDS = {"document_id", "pdf_url", "license_status", "status", "source_url"}
MAX_BYTES = 100 * 1024 * 1024


@dataclass(frozen=True)
class Source:
    document_id: str
    source_url: str
    pdf_url: str
    license_status: str
    status: str


@dataclass(frozen=True)
class Result:
    document_id: str
    status: str
    source_url: str
    pdf_url: str
    sha256: str = ""
    local_path: str = ""
    size_bytes: int = 0
    detail: str = ""


def validate_url(url: str) -> None:
    """Allow only HTTPS requests to explicitly trusted source hosts."""
    info = urlsplit(url)
    if (
        info.scheme != "https"
        or info.hostname not in ALLOWED_HOSTS
        or info.username is not None
        or info.password is not None
        or info.port not in (None, 443)
    ):
        raise ValueError(f"URL not allowed: {url}")


class SafeRedirectHandler(HTTPRedirectHandler):
    def redirect_request(
        self,
        req: Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> Request | None:
        validate_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def read_manifest(path: Path) -> list[Source]:
    sources: list[Source] = []
    ids: set[str] = set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not REQUIRED_FIELDS.issubset(reader.fieldnames or []):
            missing = REQUIRED_FIELDS - set(reader.fieldnames or [])
            raise ValueError(f"Missing manifest columns: {missing}")
        for row in reader:
            fields = {key: (row.get(key) or "").strip() for key in REQUIRED_FIELDS}
            document_id = fields["document_id"]
            if not re.fullmatch(r"DOC-\d{3,}", document_id) or document_id in ids:
                raise ValueError(f"Invalid or duplicate document ID: {document_id}")
            ids.add(document_id)
            sources.append(Source(**fields))
    return sources


def fetch_pdf(url: str) -> bytes:
    validate_url(url)
    opener = build_opener(SafeRedirectHandler())
    request = Request(url, headers={"User-Agent": "AgroRAG/0.1 research corpus"})
    for attempt in range(3):
        try:
            with opener.open(request, timeout=30) as response:
                validate_url(response.geturl())
                body: bytes = response.read(MAX_BYTES + 1)
            if len(body) > MAX_BYTES:
                raise ValueError("PDF exceeds size limit")
            validate_pdf(body)
            return body
        except HTTPError as error:
            if error.code not in {429, 500, 502, 503, 504} or attempt == 2:
                raise
            # Respect the server rather than retrying a rate-limited URL immediately.
            if error.code == 429:
                raise
        except (URLError, TimeoutError):
            if attempt == 2:
                raise
        time.sleep(2**attempt)
    raise RuntimeError("Download attempts exhausted")


def validate_pdf(body: bytes) -> None:
    if not body.startswith(b"%PDF-") or b"%%EOF" not in body[-2048:]:
        raise ValueError("Content is not a recognizable complete PDF")


def ingest(
    source: Source,
    output_dir: Path,
    dry_run: bool = False,
    fetch: Callable[[str], bytes] = fetch_pdf,
) -> Result:
    def result(status: str, **kwargs: str | int) -> Result:
        return Result(
            document_id=source.document_id,
            status=status,
            source_url=source.source_url,
            pdf_url=source.pdf_url,
            sha256=str(kwargs.get("sha256", "")),
            local_path=str(kwargs.get("local_path", "")),
            size_bytes=int(kwargs.get("size_bytes", 0)),
            detail=str(kwargs.get("detail", "")),
        )

    if source.status != "approved" or source.license_status != "approved":
        return result("skipped_review", detail="Source and usage conditions need review")
    if not source.pdf_url:
        return result("missing_pdf_url")
    try:
        validate_url(source.pdf_url)
        if dry_run:
            return result("ready")
        body = fetch(source.pdf_url)
        validate_pdf(body)
        digest = hashlib.sha256(body).hexdigest()
        output_dir.mkdir(parents=True, exist_ok=True)
        destination = output_dir / f"{digest}.pdf"
        if destination.exists():
            if hashlib.sha256(destination.read_bytes()).hexdigest() != digest:
                raise ValueError("Existing content-addressed file has an invalid hash")
            status = "duplicate_or_existing"
        else:
            with NamedTemporaryFile(dir=output_dir, delete=False) as temporary:
                temp_path = Path(temporary.name)
                try:
                    temporary.write(body)
                    temporary.flush()
                    temporary.close()
                    temp_path.replace(destination)
                finally:
                    temp_path.unlink(missing_ok=True)
            status = "downloaded"
        return result(
            status,
            sha256=digest,
            local_path=str(destination),
            size_bytes=len(body),
        )
    except (OSError, ValueError, RuntimeError) as error:
        return result("failed", detail=str(error))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("data/manifests/sources.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--report-dir", type=Path, default=Path("data/manifests/runs"))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--id", action="append", dest="ids", help="Select one or more IDs")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    sources = read_manifest(args.manifest)
    if args.ids:
        known = {source.document_id for source in sources}
        unknown = set(args.ids) - known
        if unknown:
            parser.error(f"Unknown IDs: {sorted(unknown)}")
        sources = [source for source in sources if source.document_id in args.ids]
    results: list[Result] = []
    for source in sources:
        outcome = ingest(source, args.output_dir, dry_run=args.dry_run)
        results.append(outcome)
        LOGGER.info("%s: %s %s", outcome.document_id, outcome.status, outcome.detail)
        if not args.dry_run and outcome.status in {"downloaded", "duplicate_or_existing", "failed"}:
            time.sleep(1)
    counts: dict[str, int] = {}
    for outcome in results:
        counts[outcome.status] = counts.get(outcome.status, 0) + 1
    LOGGER.info("Summary: %s", counts)
    if not args.dry_run:
        args.report_dir.mkdir(parents=True, exist_ok=True)
        run_id = f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}"
        report = args.report_dir / f"{run_id}.json"
        report.write_text(
            json.dumps(
                {
                    "run_id": run_id,
                    "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
                    "counts": counts,
                    "results": [asdict(outcome) for outcome in results],
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        LOGGER.info("Report: %s", report)
    return int(any(outcome.status == "failed" for outcome in results))


if __name__ == "__main__":
    raise SystemExit(main())
