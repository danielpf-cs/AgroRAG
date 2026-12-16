"""Build deterministic, source-traceable retrieval chunks from Docling artifacts."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from importlib.metadata import version
from pathlib import Path
from typing import Any

VERSION = "chunking-v1"
STRATEGIES = ("fixed", "hierarchical", "hybrid")
ENCODING = "cl100k_base"
EXCLUDED = {"page_header", "page_footer"}
Count = Callable[[str], int]


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def digest(text: str) -> str:
    return sha(text.encode("utf-8"))


def compact(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False)


def read(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


@dataclass(frozen=True)
class Unit:
    evidence_id: str
    document_id: str
    source_sha256: str
    pages: tuple[int, ...]
    text: str
    label: str
    section: tuple[str, ...]
    kind: str = "texts"
    orphan: bool = False
    # start/end character positions in rendered table, original cell coordinates
    cells: tuple[tuple[int, int, int, int], ...] = field(default_factory=tuple)


def walk(data: dict[str, Any]) -> Iterator[tuple[str, dict[str, Any], bool]]:
    """Follow the Docling reading tree, including descendants of groups/pictures."""
    seen: set[str] = set()

    def visit(ref: str, in_picture: bool = False) -> Iterator[tuple[str, dict[str, Any], bool]]:
        if ref in seen:
            return
        seen.add(ref)
        pieces = ref.split("/")
        if len(pieces) != 3 or pieces[0] != "#" or not pieces[2].isdigit():
            raise ValueError(f"Unsupported Docling reference: {ref}")
        collection = pieces[1]
        node = data[collection][int(pieces[2])]
        is_picture = in_picture or collection == "pictures"
        yield ref, node, is_picture
        for child in node.get("children", []):
            yield from visit(child["$ref"], is_picture)

    for child in data["body"]["children"]:
        yield from visit(child["$ref"])


def render_table(data: dict[str, Any]) -> tuple[str, tuple[tuple[int, int, int, int], ...]]:
    """Render each cell once; retain spans and original row/column coordinates."""
    cells = sorted(
        data["table_cells"],
        key=lambda c: (
            c["start_row_offset_idx"],
            c["start_col_offset_idx"],
            c["end_row_offset_idx"],
            c["end_col_offset_idx"],
            c["text"],
        ),
    )
    output = ""
    spans = []
    previous_row = -1
    for cell in cells:
        row, col = cell["start_row_offset_idx"], cell["start_col_offset_idx"]
        if row != previous_row:
            output += ("\n" if output else "") + f"R{row + 1}: "
            previous_row = row
        else:
            output += " | "
        span = f"C{col + 1}[{cell['end_row_offset_idx'] - row}x{cell['end_col_offset_idx'] - col}]"
        output += span + ": "
        text = str(cell["text"])
        start = len(output)
        output += text
        if text.strip():
            spans.append((start, len(output), row, col))
    return output, tuple(spans)


def load_units(root: Path) -> tuple[list[Unit], dict[str, Any]]:
    corpus = read(root / "manifests/corpus_v1.json")
    corpus_hash = corpus.pop("corpus_sha256")
    if digest(json.dumps(corpus, sort_keys=True)) != corpus_hash:
        raise ValueError("Corpus checksum mismatch")
    evaluation = root / "evaluation"
    catalog_path = evaluation / "evidence_catalog_v1.jsonl"
    catalog_hash = sha(catalog_path.read_bytes())
    benchmark = read(evaluation / "benchmark_v1/manifest.json")
    if (benchmark["corpus_sha256"], benchmark["catalog_sha256"]) != (corpus_hash, catalog_hash):
        raise ValueError("Benchmark/catalog mismatch")
    for fname, checksum in benchmark["files_sha256"].items():
        if sha((evaluation / "benchmark_v1" / fname).read_bytes()) != checksum:
            raise ValueError(f"Benchmark checksum mismatch: {fname}")
    catalog: dict[str, dict[str, Any]] = {}
    for line in catalog_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        eid = record["evidence_id"]
        if eid in catalog:
            raise ValueError(f"Duplicate evidence: {eid}")
        catalog[eid] = record
    seen: set[str] = set()
    units: list[Unit] = []
    excluded: Counter[str] = Counter()
    orphan_count = 0
    for doc in sorted(corpus["documents"], key=lambda d: d["document_id"]):
        doc_id = doc["document_id"]
        headings: list[tuple[int, str]] = []
        artifacts = sorted(
            (a for a in doc["artifacts"] if Path(a["path"]).name == "document.json"),
            key=lambda a: a["path"],
        )
        for artifact in artifacts:
            path = root / artifact["path"]
            raw = path.read_bytes()
            artifact_hash = sha(raw)
            if artifact_hash != artifact["sha256"]:
                raise ValueError(f"Artifact checksum mismatch: {path}")
            data = json.loads(raw)
            ordered = list(walk(data))
            linked = {ref for ref, _, _ in ordered}
            leftovers = []
            for collection in ("texts", "tables"):
                for idx, node in enumerate(data.get(collection, [])):
                    ref = node.get("self_ref", f"#/{collection}/{idx}")
                    if ref not in linked:
                        leftovers.append((ref, node, False))
            # Orphans are retained as standalone units, never inserted into a guessed section.
            for ref, node, in_picture in ordered + leftovers:
                collection = ref.split("/")[1]
                if collection not in ("texts", "tables"):
                    continue
                eid = digest(f"{doc_id}:{artifact_hash}:{ref}")
                if eid not in catalog:
                    raise ValueError(f"Missing catalog item: {doc_id} {ref}")
                if eid in seen:
                    raise ValueError(f"Repeated evidence: {eid}")
                seen.add(eid)
                record = catalog[eid]
                pages = tuple(sorted({p["page_no"] for p in node.get("prov", [])}))
                if (
                    record["document_id"] != doc_id
                    or record["source_sha256"] != doc["source_sha256"]
                    or record["batch_id"] != path.parent.name
                    or record["element_ref"] != ref
                    or record["type"] != collection
                    or tuple(record["pages"]) != pages
                    or record["label"] != node["label"]
                ):
                    raise ValueError(f"Catalog provenance mismatch: {eid}")
                label = node["label"]
                cells: tuple[tuple[int, int, int, int], ...] = ()
                if collection == "texts":
                    if node.get("text", "") != record.get("text", ""):
                        raise ValueError(f"Text mismatch: {eid}")
                    text = str(node.get("text", ""))
                else:
                    if node.get("data") != record.get("table_data"):
                        raise ValueError(f"Table mismatch: {eid}")
                    text, cells = render_table(node["data"])
                if not text.strip() or label in EXCLUDED:
                    excluded[label if label in EXCLUDED else "empty"] += 1
                    continue
                orphan = ref not in linked
                if orphan:
                    orphan_count += 1
                if not orphan and not in_picture and label in ("title", "section_header"):
                    level = int(node.get("level") or 1)
                    while headings and headings[-1][0] >= level:
                        headings.pop()
                    headings.append((level, text.strip()))
                units.append(
                    Unit(
                        eid,
                        doc_id,
                        doc["source_sha256"],
                        pages,
                        text,
                        label,
                        () if orphan else tuple(t for _, t in headings),
                        collection,
                        orphan,
                        cells,
                    )
                )
    if seen != set(catalog):
        raise ValueError(f"Unmapped catalog elements: {len(set(catalog) - seen)}")
    manifest = {
        "corpus_sha256": corpus_hash,
        "catalog_sha256": catalog_hash,
        "catalog_items": len(catalog),
        "indexed_units": len(units),
        "excluded": dict(excluded),
        "orphans": orphan_count,
    }
    return units, manifest


def partition(units: list[Unit], strategy: str) -> list[list[Unit]]:
    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown strategy: {strategy}")
    result: list[list[Unit]] = []
    for unit in units:
        if not result:
            result.append([unit])
            continue
        previous = result[-1][-1]
        boundary = (
            unit.document_id != previous.document_id
            or unit.orphan
            or previous.orphan
            or (strategy != "fixed" and unit.section != previous.section)
            or (strategy == "hybrid" and (unit.kind == "tables" or previous.kind == "tables"))
        )
        if boundary:
            result.append([unit])
        else:
            result[-1].append(unit)
    return result


def end_at(text: str, start: int, budget: int, count: Count) -> int:
    """Find a valid character boundary without splitting encoded UTF-8 characters."""
    low = start + 1
    high = len(text)
    best = start
    # Bound the initial search for long documents; expand until budget is exceeded.
    high = min(high, start + max(64, budget * 8))
    while high < len(text) and count(text[start:high]) <= budget:
        high = min(len(text), start + (high - start) * 2)
    while low <= high:
        middle = (low + high) // 2
        if count(text[start:middle]) <= budget:
            best = middle
            low = middle + 1
        else:
            high = middle - 1
    if best == start:
        raise ValueError("Token budget too small to fit one character")
    return best


def overlap_start(text: str, start: int, end: int, overlap: int, count: Count) -> int:
    if overlap == 0:
        return end
    low, high = start + 1, end
    best = end
    while low <= high:
        middle = (low + high) // 2
        if count(text[middle:end]) <= overlap:
            best = middle
            high = middle - 1
        else:
            low = middle + 1
    return best


def windows(
    units: list[Unit], strategy: str, budget: int, overlap: int, count: Count
) -> Iterator[dict[str, Any]]:
    if budget < 8 or not 0 <= overlap < budget // 2:
        raise ValueError("Require token budget >= 8 and overlap < half the budget")
    text = ""
    positions: list[tuple[int, int, Unit]] = []
    for unit in units:
        if text:
            text += "\n\n"
        start = len(text)
        text += unit.text
        positions.append((start, len(text), unit))
    start = 0
    while start < len(text):
        end = end_at(text, start, budget, count)
        if end < len(text):
            # Structural strategies prefer whole items when close to the token budget.
            boundaries = [
                b for _, b, _ in positions if start < b <= end and b - start >= (end - start) * 0.75
            ]
            if strategy != "fixed" and boundaries:
                end = boundaries[-1]
            elif strategy != "fixed":
                newline = text.rfind("\n", start + (end - start) // 2, end)
                if newline > start:
                    end = newline + 1
            else:
                space = text.rfind(" ", start + (end - start) // 2, end)
                if space > start:
                    end = space + 1
        # Trimming avoids whitespace-only chunks; offsets still match the source text.
        fragment = text[start:end]
        left = start + len(fragment) - len(fragment.lstrip())
        right = end - (len(fragment) - len(fragment.rstrip()))
        value = text[left:right]
        spans: list[dict[str, Any]] = []
        pages: set[int] = set()
        paths: list[tuple[str, ...]] = []
        if value:
            for a, b, unit in positions:
                lo, hi = max(a, left), min(b, right)
                if lo >= hi or not text[lo:hi].strip():
                    continue
                pages.update(unit.pages)
                paths.append(unit.section)
                spans.append(
                    {
                        "evidence_id": unit.evidence_id,
                        "start": lo - a,
                        "end": hi - a,
                        "complete": lo <= a and hi >= b,
                        "chunk_start": lo - left,
                        "chunk_end": hi - left,
                        "type": unit.kind,
                        "section_path": list(unit.section),
                        "pages": list(unit.pages),
                        "table_cells": [
                            {"row": r, "col": c}
                            for x, y, r, c in unit.cells
                            if lo - a <= x and y <= hi - a
                        ],
                    }
                )
            if not spans or count(value) > budget:
                raise ValueError("Chunk violates source/token invariant")
            common = list(paths[0])
            for section in paths[1:]:
                while common and tuple(common) != section[: len(common)]:
                    common.pop()
            descriptor = {
                "strategy": strategy,
                "budget": budget,
                "overlap": overlap,
                "spans": spans,
                "text": value,
            }
            yield {
                "chunk_id": digest(compact(descriptor)),
                "document_id": units[0].document_id,
                "source_sha256": units[0].source_sha256,
                "text": value,
                "token_count": count(value),
                "pages": sorted(pages),
                "section_path": common,
                "evidence_ids": sorted({s["evidence_id"] for s in spans}),
                "evidence_spans": spans,
                "chunking_strategy": strategy,
            }
        if end == len(text):
            break
        start = max(start + 1, overlap_start(text, start, end, overlap, count))


def build_chunks(
    units: list[Unit], strategy: str, budget: int, overlap: int, count: Count
) -> list[dict[str, Any]]:
    result = []
    seen: set[str] = set()
    for group in partition(units, strategy):
        for chunk in windows(group, strategy, budget, overlap, count):
            if chunk["chunk_id"] in seen:
                continue
            seen.add(chunk["chunk_id"])
            result.append(chunk)
    expected = {u.evidence_id for u in units}
    observed = {eid for c in result for eid in c["evidence_ids"]}
    if observed != expected:
        raise ValueError(f"Chunk evidence coverage mismatch: {len(expected - observed)}")
    return result


def write_once(path: Path, content: str) -> None:
    if path.exists():
        if path.read_text(encoding="utf-8") != content:
            raise ValueError(f"Refusing to overwrite existing chunk run: {path}")
        return
    temp = path.with_suffix(".tmp")
    temp.write_text(content, encoding="utf-8")
    temp.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--strategy", choices=(*STRATEGIES, "all"), default="all")
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--overlap", type=int, default=64)
    args = parser.parse_args()
    units, base = load_units(args.root)
    token_module = importlib.import_module("tiktoken")
    encoder = token_module.get_encoding(ENCODING)

    def count(text: str) -> int:
        return len(encoder.encode(text, disallowed_special=()))

    runs = STRATEGIES if args.strategy == "all" else (args.strategy,)
    for strategy in runs:
        chunks = build_chunks(units, strategy, args.max_tokens, args.overlap, count)
        out = (
            args.root
            / "retrieval/chunks"
            / (f"{VERSION}-{strategy}-{ENCODING}-{args.max_tokens}-{args.overlap}")
        )
        out.mkdir(parents=True, exist_ok=True)
        payload = "".join(compact(chunk) + "\n" for chunk in chunks)
        write_once(out / "chunks.jsonl", payload)
        manifest = {
            **base,
            "version": VERSION,
            "strategy": strategy,
            "encoding": ENCODING,
            "tokenizer_version": version("tiktoken"),
            "max_tokens": args.max_tokens,
            "overlap": args.overlap,
            "chunks": len(chunks),
            "min_tokens": min(c["token_count"] for c in chunks),
            "max_observed_tokens": max(c["token_count"] for c in chunks),
            "mean_tokens": sum(c["token_count"] for c in chunks) / len(chunks),
            "sha256": sha(payload.encode("utf-8")),
            "evidence_coverage": 1.0,
        }
        write_once(out / "manifest.json", compact(manifest) + "\n")
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
        print(f"Output: {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
