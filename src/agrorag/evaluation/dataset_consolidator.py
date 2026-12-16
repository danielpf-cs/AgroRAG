"""Freeze an automatically screened benchmark and make a leakage-aware split."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from agrorag.evaluation import dataset_builder as single
from agrorag.evaluation import multi_evidence_dataset_builder as multi
from agrorag.evaluation import table_dataset_builder as table
from agrorag.evaluation import unanswerable_dataset_builder as negative

VERSION = "benchmark-v1"
QUOTAS = {
    "factual": 20,
    "conceptual": 12,
    "numerical_tabular": 10,
    "comparative": 8,
    "multi_hop": 5,
    "unanswerable": 5,
}
TEST_QUOTAS = dict(zip(QUOTAS, (7, 4, 3, 3, 1, 2), strict=True))


class Ref(BaseModel):
    evidence_id: str
    document_id: str
    source_sha256: str
    pages: list[int]
    batch_id: str
    element_ref: str


class Item(BaseModel):
    question_id: str
    question_type: str
    question: str
    reference_answer: str
    evidence_ids: list[str]
    evidence: list[Ref]
    checkpoint: str
    checkpoint_sha256: str
    answerable: bool


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def verify_negative_audits(
    evaluation: Path, rows: list[dict[str, object]], corpus_hash: str, catalog_hash: str
) -> set[str]:
    shards = negative.make_shards(negative.compact_rows(rows))
    folder = evaluation / "unanswerable_v1"
    paths = sorted(folder.glob("shard-*.json"))
    if len(paths) != len(shards) or not paths:
        raise ValueError("Incomplete negative-question audit")
    fingerprint = single.digest(
        json.dumps(
            {
                "prompt": negative.PROMPT,
                "questions": negative.CANDIDATES,
                "model": single.JUDGE_MODEL,
            },
            sort_keys=True,
        )
    )
    eligible = set(negative.CANDIDATES)
    for i, (path, shard) in enumerate(zip(paths, shards, strict=True), 1):
        row = load_json(path)
        expected = {
            "pipeline_version": negative.VERSION,
            "corpus_sha256": corpus_hash,
            "catalog_sha256": catalog_hash,
            "audit_fingerprint": fingerprint,
            "shard_sha256": single.digest(json.dumps(shard, sort_keys=True, ensure_ascii=False)),
        }
        if path.name != f"shard-{i:04d}.json" or any(row.get(k) != v for k, v in expected.items()):
            raise ValueError(f"Incompatible audit: {path}")
        audit = negative.Audit.model_validate(row["audit"])
        negative.validate_audit(audit, shard)
        eligible.intersection_update(
            finding.question_id for finding in audit.findings if finding.status == "none"
        )
    return eligible


def refs_match(ref: Ref, record: dict[str, Any]) -> bool:
    return all(record.get(key) == value for key, value in ref.model_dump().items())


def load_items(root: Path) -> tuple[list[Item], dict[str, dict[str, object]], str, str]:
    manifest = load_json(root / "manifests/corpus_v1.json")
    corpus_hash = str(manifest.pop("corpus_sha256"))
    if single.digest(json.dumps(manifest, sort_keys=True)) != corpus_hash:
        raise ValueError("Corpus manifest mismatch")
    evaluation = root / "evaluation"
    catalog_path = evaluation / "evidence_catalog_v1.jsonl"
    catalog_hash = sha(catalog_path)
    rows = single.read_jsonl(catalog_path)
    catalog = {str(row["evidence_id"]): row for row in rows}
    if len(catalog) != len(rows):
        raise ValueError("Duplicate evidence in catalog")
    eligible_negatives = verify_negative_audits(evaluation, rows, corpus_hash, catalog_hash)
    items: list[Item] = []
    seen: set[str] = set()
    folders = {
        "single_evidence_v1": {"factual", "conceptual"},
        "table_lookup_v1": {"numerical_tabular"},
        "multi_evidence_v1": {"comparative", "multi_hop"},
        "unanswerable_v1": {"unanswerable"},
    }
    for folder, allowed_types in folders.items():
        pattern = "approved-*.json" if folder == "unanswerable_v1" else "*.json"
        for path in sorted((evaluation / folder).glob(pattern)):
            row = load_json(path)
            if row.get("review_status") != "auto_approved":
                continue
            if any(
                row.get(k) != v
                for k, v in {
                    "corpus_sha256": corpus_hash,
                    "catalog_sha256": catalog_hash,
                }.items()
            ):
                raise ValueError(f"Checkpoint corpus/catalog mismatch: {path}")
            candidate = row["candidate"]
            kind = candidate["question_type"]
            if kind not in allowed_types:
                raise ValueError(f"Unexpected question type: {path}")
            question = single.normalize(candidate["question"])
            answer = candidate["reference_answer"]
            normalized = question.casefold()
            if not question or not single.normalize(answer) or normalized in seen:
                raise ValueError(f"Empty or repeated question: {path}")
            seen.add(normalized)
            ids: list[str] = (
                candidate["evidence_ids"]
                if kind in ("comparative", "multi_hop", "unanswerable")
                else [candidate["evidence_id"]]
            )
            expected_size = (
                0 if kind == "unanswerable" else (2 if kind in ("comparative", "multi_hop") else 1)
            )
            if len(ids) != expected_size or len(set(ids)) != expected_size:
                raise ValueError(f"Incorrect evidence count: {path}")
            refs = [Ref.model_validate(catalog[eid]) for eid in ids]
            if any(not ref.pages for ref in refs):
                raise ValueError(f"Missing pages: {path}")
            if folder == "single_evidence_v1":
                source = single.Evidence.model_validate(catalog[ids[0]])
                item = single.Candidate.model_validate(candidate)
                if not (
                    refs_match(refs[0], row)
                    and single.validate_candidate(item, source, item.question_type)
                    and row["requested_type"] == kind
                    and single.approved(single.Judge.model_validate(row["judge"]), source)
                ):
                    raise ValueError(f"Invalid single-evidence approval: {path}")
            elif folder == "table_lookup_v1":
                target = table.Target.model_validate(row["target"])
                source_table = table.TableEvidence.model_validate(catalog[ids[0]])
                if not (
                    refs_match(refs[0], row)
                    and target in table.targets(source_table)
                    and target.reference_answer == answer
                    and target.key == row["target_id"]
                    and table.valid_question(
                        table.Question.model_validate(row["generator_output"]), target
                    )
                    and table.accepted(table.TableJudge.model_validate(row["judge"]))
                ):
                    raise ValueError(f"Invalid table approval: {path}")
            elif folder == "multi_evidence_v1":
                pair = multi.Pair(
                    a=single.Evidence.model_validate(catalog[ids[0]]),
                    b=single.Evidence.model_validate(catalog[ids[1]]),
                    score=row["pair_score"],
                )
                item2 = multi.Candidate.model_validate(candidate)
                checkpoint_refs = {r["evidence_id"]: r for r in row["evidence"]}
                if not (
                    all(refs_match(ref, checkpoint_refs[ref.evidence_id]) for ref in refs)
                    and row["requested_type"] == kind
                    and multi.validate_candidate(item2, pair, item2.question_type)
                    and multi.approved(multi.Judge.model_validate(row["judge"]))
                ):
                    raise ValueError(f"Invalid multi-evidence approval: {path}")
            else:
                qid = row["question_id"]
                if (
                    qid not in eligible_negatives
                    or question != negative.CANDIDATES[qid]
                    or path.name != f"approved-{qid}.json"
                ):
                    raise ValueError(f"Invalid negative approval: {path}")
            items.append(
                Item(
                    question_id=single.digest(f"{corpus_hash}:{normalized}"),
                    question_type=kind,
                    question=question,
                    reference_answer=answer,
                    evidence_ids=ids,
                    evidence=refs,
                    checkpoint=path.relative_to(evaluation).as_posix(),
                    checkpoint_sha256=sha(path),
                    answerable=kind != "unanswerable",
                )
            )
    if Counter(item.question_type for item in items) != QUOTAS:
        raise ValueError(f"Unexpected counts: {Counter(item.question_type for item in items)}")
    return sorted(items, key=lambda item: item.question_id), catalog, corpus_hash, catalog_hash


def words(text: str) -> set[str]:
    return set(re.findall(r"[^\W_]+", text.casefold()))


def similar(a: str, b: str) -> bool:
    x, y = words(a), words(b)
    return len(x & y) >= 5 and len(x & y) / len(x | y) >= 0.75


def groups_for(items: list[Item], catalog: dict[str, dict[str, object]]) -> list[list[int]]:
    parents = list(range(len(items)))

    def find(i: int) -> int:
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    def join(a: int, b: int) -> None:
        parents[find(b)] = find(a)

    owners: dict[tuple[str, ...], int] = {}
    for i, item in enumerate(items):
        keys: set[tuple[str, ...]] = set()
        for ref in item.evidence:
            keys.add(("id", ref.evidence_id))
            keys.update(("page", ref.source_sha256, str(page)) for page in ref.pages)
            value = catalog[ref.evidence_id].get("text")
            if isinstance(value, str) and single.normalize(value):
                keys.add(("text", single.digest(single.normalize(value).casefold())))
        for key in sorted(keys):
            if key in owners:
                join(i, owners[key])
            else:
                owners[key] = i
        for j in range(i):
            if similar(item.question, items[j].question):
                join(i, j)
    result: dict[int, list[int]] = {}
    for i in range(len(items)):
        result.setdefault(find(i), []).append(i)
    return sorted(result.values(), key=lambda group: group[0])


def split(items: list[Item], groups: list[list[int]]) -> tuple[list[Item], list[Item]]:
    kinds = list(QUOTAS)
    target = tuple(TEST_QUOTAS[k] for k in kinds)
    # Exact search over reachable category-count vectors, with a bounded test size.
    limit = min(25, len(items) - 1)
    states: dict[tuple[int, ...], int] = {(0,) * len(kinds): 0}
    for i, group in enumerate(groups):
        counts = Counter(items[j].question_type for j in group)
        vector = tuple(counts[k] for k in kinds)
        for state, mask in list(states.items()):
            next_state = tuple(a + b for a, b in zip(state, vector, strict=True))
            if sum(next_state) <= limit and next_state not in states:
                states[next_state] = mask | (1 << i)
    total = Counter(item.question_type for item in items)
    feasible = [state for state in states if 0 < sum(state) < len(items)]
    if not feasible:
        raise ValueError("No nonempty group-preserving split exists")

    def cost(state: tuple[int, ...]) -> tuple[int, int, int, tuple[int, ...]]:
        missing = sum(
            count == 0 or count == total[kind] for count, kind in zip(state, kinds, strict=True)
        )
        return (
            abs(sum(state) - sum(target)),
            missing,
            sum(abs(a - b) for a, b in zip(state, target, strict=True)),
            state,
        )

    best = min(feasible, key=cost)
    mask = states[best]
    test_indices = {j for i, group in enumerate(groups) if mask & (1 << i) for j in group}
    dev = [item for j, item in enumerate(items) if j not in test_indices]
    test = [item for j, item in enumerate(items) if j in test_indices]
    return dev, test


def write_once(path: Path, payload: str) -> None:
    if path.exists():
        if path.read_text(encoding="utf-8") != payload:
            raise ValueError(f"Refusing to change frozen benchmark: {path}")
        return
    temp = path.with_suffix(".tmp")
    temp.write_text(payload, encoding="utf-8")
    temp.replace(path)


def freeze(
    out: Path, items: list[Item], groups: list[list[int]], corpus_hash: str, catalog_hash: str
) -> dict[str, object]:
    dev, test = split(items, groups)
    dev_ids = {item.question_id for item in dev}
    test_ids = {item.question_id for item in test}
    assert not dev_ids & test_ids and len(dev_ids | test_ids) == len(items)
    for group in groups:
        ids = {items[i].question_id for i in group}
        assert ids <= dev_ids or ids <= test_ids
    out.mkdir(parents=True, exist_ok=True)
    group_ids = {
        items[j].question_id: single.digest(":".join(items[i].question_id for i in group))
        for group in groups
        for j in group
    }
    hashes: dict[str, str] = {}
    for name, selection in (("dataset", items), ("dev", dev), ("test", test)):
        payload = "".join(
            json.dumps(
                {
                    **item.model_dump(),
                    "split": "dev" if item.question_id in dev_ids else "test",
                    "group_id": group_ids[item.question_id],
                },
                ensure_ascii=False,
                sort_keys=True,
            )
            + "\n"
            for item in selection
        )
        path = out / f"{name}.jsonl"
        write_once(path, payload)
        hashes[path.name] = sha(path)
    manifest: dict[str, object] = {
        "version": VERSION,
        "corpus_sha256": corpus_hash,
        "catalog_sha256": catalog_hash,
        "total": len(items),
        "dev_count": len(dev),
        "test_count": len(test),
        "dev_types": dict(Counter(item.question_type for item in dev)),
        "test_types": dict(Counter(item.question_type for item in test)),
        "group_count": len(groups),
        "largest_group": max(map(len, groups)),
        "target_test_types": TEST_QUOTAS,
        "files_sha256": hashes,
        "split_method": "grouped count optimization; evidence ID, source page, exact text,"
        " question token Jaccard >= 0.75 with >= 5 shared tokens",
        "limitations": [
            "Synthetic benchmark; automated LLM screening, not independent human review.",
            "Unanswerable screening covers text and tables, not images or external sources.",
            "Unanswerable selection includes market-2 instead of measurements.",
            "Lexical grouping does not guarantee absence of semantic overlap.",
            "Both splits retrieve from the same frozen corpus; this is not document holdout.",
        ],
    }
    write_once(
        out / "manifest.json",
        json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
    )
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    items, catalog, corpus_hash, catalog_hash = load_items(args.root)
    groups = groups_for(items, catalog)
    result = freeze(args.root / "evaluation/benchmark_v1", items, groups, corpus_hash, catalog_hash)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
