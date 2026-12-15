"""Run the existing Docling parser in sequential, resumable subprocesses."""

from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys
from collections.abc import Callable, Sequence
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from pypdf import PdfReader

from agrorag.parsing.docling_parser import DownloadedDocument, resolve_document

LOGGER = logging.getLogger(__name__)
PageRange = tuple[int, int]
ARTIFACTS = ("document.json", "document.md", "metadata.json")


def page_ranges(end: int, size: int) -> list[PageRange]:
    if end < 1 or size < 1:
        raise ValueError("End page and batch size must be positive")
    return [(first, min(first + size - 1, end)) for first in range(1, end + 1, size)]


def available_memory_mib() -> int:
    """Read kernel-estimated available physical memory on Linux."""
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) // 1024
    raise RuntimeError("Cannot determine available memory")


def validate_batch(
    directory: Path,
    source: DownloadedDocument,
    pages: PageRange,
    parser_version: str,
) -> None:
    """Reject incomplete outputs or checkpoints from another source/config."""
    for filename in ARTIFACTS:
        artifact = directory / filename
        if not artifact.is_file() or artifact.stat().st_size == 0:
            raise ValueError(f"Missing or empty artifact: {artifact}")
    metadata: dict[str, Any] = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    expected = {
        "document_id": source.document_id,
        "source_sha256": source.sha256,
        "parser": "docling",
        "parser_version": parser_version,
        "page_range": list(pages),
        "status": "success",
        "scope": "preview",
    }
    for key, value in expected.items():
        if metadata.get(key) != value:
            raise ValueError(f"Checkpoint mismatch ({key}): {directory}")
    document = json.loads((directory / "document.json").read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise ValueError(f"Invalid document JSON: {directory}")


def run_batches(
    source: DownloadedDocument,
    output_dir: Path,
    parser_version: str,
    end: int,
    size: int,
    convert: Callable[[PageRange, Path], Path],
    min_available_mib: int = 3072,
    max_batches: int | None = None,
    memory: Callable[[], int] = available_memory_mib,
) -> Path:
    """Persist each batch independently; completed directories are checkpoints."""
    if max_batches is not None and max_batches < 1:
        raise ValueError("max_batches must be positive")
    if min_available_mib < 0:
        raise ValueError("min_available_mib cannot be negative")
    ranges = page_ranges(end, size)
    root = (
        output_dir
        / "_batches"
        / source.document_id
        / source.sha256
        / f"docling-{parser_version}-size-{size}-end-{end}"
    )
    root.mkdir(parents=True, exist_ok=True)
    completed = 0
    for index, pages in enumerate(ranges, start=1):
        start, stop = pages
        target = root / f"pages-{start:05d}-{stop:05d}"
        if target.exists():
            validate_batch(target, source, pages, parser_version)
            LOGGER.info("Checkpoint %d/%d: pages %d-%d", index, len(ranges), start, stop)
            continue
        if max_batches is not None and completed >= max_batches:
            LOGGER.info("Batch limit reached; rerun the same command to continue")
            break
        free = memory()
        if free < min_available_mib:
            raise RuntimeError(f"Only {free} MiB available; stopping before next batch")
        LOGGER.info(
            "Batch %d/%d: pages %d-%d; available RAM = %d MiB",
            index,
            len(ranges),
            start,
            stop,
            free,
        )
        with TemporaryDirectory(prefix=".batch-", dir=root) as staging:
            artifacts = convert(pages, Path(staging))
            validate_batch(artifacts, source, pages, parser_version)
            if target.exists():
                raise FileExistsError(f"Concurrent batch output: {target}")
            artifacts.rename(target)
        completed += 1
        LOGGER.info("Saved checkpoint: %s", target)
    LOGGER.info("New batches completed: %d; output: %s", completed, root)
    return root


def main(argv: Sequence[str] | None = None) -> int:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--id", required=True, dest="document_id")
    cli.add_argument("--end", type=int, help="Last PDF page (inclusive)")
    cli.add_argument("--batch-size", type=int, default=3)
    cli.add_argument("--max-batches", type=int)
    cli.add_argument("--min-available-mib", type=int, default=3072)
    cli.add_argument("--manifest", type=Path, default=Path("data/manifests/sources.csv"))
    cli.add_argument("--runs-dir", type=Path, default=Path("data/manifests/runs"))
    cli.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    cli.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    cli.add_argument("--plan-only", action="store_true")
    args = cli.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    def convert(pages: PageRange, staging: Path) -> Path:
        env = os.environ.copy()
        env.update({"DOCLING_NUM_THREADS": "2", "OMP_NUM_THREADS": "2", "CUDA_VISIBLE_DEVICES": ""})
        start, stop = pages
        subprocess.run(
            [
                sys.executable,
                "-m",
                "agrorag.parsing.docling_parser",
                "--id",
                args.document_id,
                "--pages",
                str(start),
                str(stop),
                "--manifest",
                str(args.manifest),
                "--runs-dir",
                str(args.runs_dir),
                "--raw-dir",
                str(args.raw_dir),
                "--output-dir",
                str(staging),
            ],
            env=env,
            check=True,
        )
        return staging / "_previews" / str(args.document_id) / f"pages-{start}-{stop}"

    try:
        source = resolve_document(args.document_id, args.manifest, args.runs_dir, args.raw_dir)
        page_count = len(PdfReader(source.path).pages)
        LOGGER.info("Detected %d PDF pages", page_count)

        if args.end is not None and args.end != page_count:
            raise ValueError("End page does not match PDF page count")

        if args.plan_only:
            LOGGER.info("Planned batches: %d", len(page_ranges(page_count, args.batch_size)))
            return 0

        run_batches(
            source,
            args.output_dir,
            version("docling"),
            page_count,
            args.batch_size,
            convert,
            args.min_available_mib,
            args.max_batches,
        )
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        LOGGER.error("%s; previously completed checkpoints are retained", error)
        return 1
    except KeyboardInterrupt:
        LOGGER.warning("Interrupted; completed checkpoints are retained")
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
