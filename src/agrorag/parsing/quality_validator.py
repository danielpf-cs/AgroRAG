"""Validate Docling batch artifacts before downstream chunking."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

HEADINGS = {"title", "section_header"}
BATCH_PATTERN = re.compile(r"pages-(\d+)-(\d+)")


def read_object(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path.name}")
    return value


def items(document: dict[str, Any], key: str) -> list[dict[str, Any]]:
    value = document.get(key)
    if not isinstance(value, list) or not all(isinstance(item, dict) for item in value):
        raise ValueError(f"Invalid {key} collection")
    return value


def provenance(item: dict[str, Any]) -> set[int]:
    value = item.get("prov", [])
    if not isinstance(value, list):
        raise ValueError("Invalid provenance list")
    pages: set[int] = set()
    for entry in value:
        if not isinstance(entry, dict) or type(entry.get("page_no")) is not int:
            raise ValueError("Invalid provenance page_no")
        pages.add(entry["page_no"])
    return pages


def validate_document(
    root: Path, document_id: str, page_count: int, batch_size: int, min_chars: int = 100
) -> dict[str, Any]:
    if page_count < 1 or batch_size < 1 or min_chars < 0:
        raise ValueError("Invalid page count, batch size or minimum text length")

    errors: list[str] = []
    warnings: list[str] = []
    actual_pages: Counter[int] = Counter()
    chars_by_page: Counter[int] = Counter()
    labels: Counter[str] = Counter()
    totals: Counter[str] = Counter()
    batch_results: list[dict[str, Any]] = []
    hashes: set[str] = set()
    versions: set[str] = set()
    expected_ranges = [
        (start, min(start + batch_size - 1, page_count))
        for start in range(1, page_count + 1, batch_size)
    ]
    expected_names = {f"pages-{start:05d}-{end:05d}" for start, end in expected_ranges}
    for child in sorted(root.iterdir()):
        if BATCH_PATTERN.fullmatch(child.name) and child.name not in expected_names:
            errors.append(f"Unexpected batch: {child.name}")

    for start, end in expected_ranges:
        name = f"pages-{start:05d}-{end:05d}"
        directory = root / name
        expected = set(range(start, end + 1))
        initial_errors = len(errors)
        result: dict[str, Any] = {"batch": name, "page_range": [start, end]}
        try:
            meta = read_object(directory / "metadata.json")
            doc = read_object(directory / "document.json")
            markdown = (directory / "document.md").read_text(encoding="utf-8")
            if not markdown.strip():
                errors.append(f"{name}: empty Markdown")
            if (
                meta.get("document_id") != document_id
                or meta.get("page_range") != [start, end]
                or meta.get("status") != "success"
                or meta.get("parser") != "docling"
            ):
                errors.append(f"{name}: metadata mismatch")
            digest = meta.get("source_sha256")
            if not isinstance(digest, str) or not re.fullmatch(r"[a-f0-9]{64}", digest):
                errors.append(f"{name}: invalid source hash")
            else:
                hashes.add(digest)
            parser_version = meta.get("parser_version")
            if not isinstance(parser_version, str) or not parser_version:
                errors.append(f"{name}: invalid parser version")
            else:
                versions.add(parser_version)
            if doc.get("schema_name") != "DoclingDocument":
                errors.append(f"{name}: unexpected document schema")
            page_map = doc.get("pages")
            if not isinstance(page_map, dict):
                raise ValueError("Invalid pages mapping")
            pages = {int(key) for key in page_map}
            actual_pages.update(pages)
            if pages != expected or len(pages) != len(page_map):
                errors.append(
                    f"{name}: missing {sorted(expected - pages)}, extra {sorted(pages - expected)}"
                )
            result["actual_pages"] = sorted(pages)

            for key in ("texts", "tables", "pictures"):
                collection = items(doc, key)
                totals[key] += len(collection)
                result[key] = len(collection)
                for index, item in enumerate(collection):
                    reference = f"{name}:{key}[{index}]"
                    refs = provenance(item)
                    totals["items"] += 1
                    if refs and refs <= pages:
                        totals["items_with_valid_provenance"] += 1
                    elif refs:
                        errors.append(f"{reference}: provenance outside batch")
                    else:
                        warnings.append(f"{reference}: missing provenance")
                    if key == "texts":
                        label = item.get("label")
                        if isinstance(label, str):
                            labels[label] += 1
                        text = item.get("text")
                        if not isinstance(text, str):
                            errors.append(f"{reference}: invalid text")
                            continue
                        length = len(text.strip())
                        totals["text_characters"] += length
                        totals["replacement_characters"] += text.count("\ufffd")
                        for page in refs & pages:
                            chars_by_page[page] += length
                    elif key == "tables":
                        data = item.get("data")
                        if not isinstance(data, dict):
                            warnings.append(f"{reference}: missing table data")
                            continue
                        rows, cols = data.get("num_rows"), data.get("num_cols")
                        cells = data.get("table_cells")
                        if (
                            type(rows) is not int
                            or type(cols) is not int
                            or rows < 1
                            or cols < 1
                            or not isinstance(cells, list)
                            or not cells
                        ):
                            warnings.append(f"{reference}: incomplete table structure")
                        else:
                            totals["tables_with_structure"] += 1
        except (OSError, ValueError, TypeError) as exc:
            errors.append(f"{name}: {exc}")
        result["status"] = "failed" if len(errors) > initial_errors else "passed"
        batch_results.append(result)

    expected_pages = set(range(1, page_count + 1))
    missing = sorted(expected_pages - actual_pages.keys())
    extra = sorted(actual_pages.keys() - expected_pages)
    duplicates = sorted(page for page, count in actual_pages.items() if count > 1)
    if missing or extra or duplicates:
        errors.append("Page coverage mismatch")
    if len(hashes) != 1 or len(versions) != 1:
        errors.append("Inconsistent or missing source hash/parser version")
    low_text = sorted(
        page for page in expected_pages & actual_pages.keys() if chars_by_page[page] < min_chars
    )
    if low_text:
        warnings.append("Low text density: review pages (blank/image/table pages may be valid)")
    if totals["replacement_characters"]:
        warnings.append("Unicode replacement characters found")
    heading_count = sum(labels[label] for label in HEADINGS)
    if not heading_count:
        warnings.append("No title or section header labels detected")
    status = "failed" if errors else "review_required" if warnings else "passed"
    return {
        "schema_version": 1,
        "document_id": document_id,
        "validated_at": datetime.now(UTC).isoformat(),
        "status": status,
        "expected_pages": page_count,
        "observed_pages": len(expected_pages & actual_pages.keys()),
        "page_coverage": round(len(expected_pages & actual_pages.keys()) / page_count, 4),
        "missing_pages": missing,
        "extra_pages": extra,
        "duplicate_pages": duplicates,
        "expected_batches": len(expected_ranges),
        "valid_batches": sum(batch["status"] == "passed" for batch in batch_results),
        "source_hashes": sorted(hashes),
        "parser_versions": sorted(versions),
        "totals": dict(totals),
        "heading_count": heading_count,
        "label_counts": dict(labels),
        "low_text_pages": low_text,
        "min_chars_per_page": min_chars,
        "approx_text_chars_by_page": {
            str(page): chars_by_page[page] for page in sorted(actual_pages)
        },
        "errors": errors,
        "warnings": warnings,
        "batches": batch_results,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-root", required=True, type=Path)
    parser.add_argument("--id", required=True, dest="document_id")
    parser.add_argument("--pages", required=True, type=int)
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--min-chars", type=int, default=100)
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        report = validate_document(
            args.batch_root, args.document_id, args.pages, args.batch_size, args.min_chars
        )
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    except (OSError, ValueError) as exc:
        print(f"Validation failed: {exc}")
        return 1
    for key in (
        "status",
        "observed_pages",
        "expected_pages",
        "page_coverage",
        "valid_batches",
        "expected_batches",
        "heading_count",
        "totals",
        "low_text_pages",
    ):
        print(f"{key}: {report[key]}")
    print(f"Errors: {len(report['errors'])}; warnings: {len(report['warnings'])}")
    print(f"Report: {args.report}")
    return int(report["status"] == "failed")


if __name__ == "__main__":
    raise SystemExit(main())
