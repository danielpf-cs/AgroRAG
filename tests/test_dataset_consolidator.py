"""Offline checks for group separation and reproducible benchmark freezing."""

import json
import tempfile
import unittest
from pathlib import Path

from agrorag.evaluation.dataset_consolidator import (
    QUOTAS,
    Item,
    Ref,
    freeze,
    groups_for,
    similar,
    split,
)


def item(i: int, kind: str = "factual", pages: list[int] | None = None) -> Item:
    refs = (
        []
        if kind == "unanswerable"
        else [
            Ref(
                evidence_id=f"e{i}",
                document_id="DOC-002",
                source_sha256="a" * 64,
                pages=pages if pages is not None else [i],
                batch_id="batch",
                element_ref=f"#/texts/{i}",
            )
        ]
    )
    return Item(
        question_id=f"q{i}",
        question_type=kind,
        question=f"Pergunta{i} detalhe{i}",
        reference_answer="Teste",
        evidence_ids=[r.evidence_id for r in refs],
        evidence=refs,
        checkpoint=f"stage/{i}.json",
        checkpoint_sha256="x" * 64,
        answerable=bool(refs),
    )


def catalog(items: list[Item]) -> dict[str, dict[str, object]]:
    return {
        ref.evidence_id: {"text": ref.evidence_id}
        for question in items
        for ref in question.evidence
    }


def all_items() -> list[Item]:
    items: list[Item] = []
    for kind, count in QUOTAS.items():
        for _ in range(count):
            items.append(item(len(items) + 1, kind))
    return items


class TestConsolidator(unittest.TestCase):
    def test_shared_pages_transitive(self) -> None:
        items = [item(1, pages=[1]), item(2, pages=[1, 2]), item(3, pages=[2]), item(4)]
        self.assertEqual(groups_for(items, catalog(items)), [[0, 1, 2], [3]])

    def test_exact_text_group(self) -> None:
        items = [item(1), item(2)]
        rows = catalog(items)
        rows["e1"]["text"] = "Texto idêntico"
        rows["e2"]["text"] = "Texto   idêntico"
        self.assertEqual(groups_for(items, rows), [[0, 1]])

    def test_similar_question(self) -> None:
        self.assertTrue(
            similar(
                "Qual é o teor de proteína bruta do feno?",
                "Qual é o teor de proteína bruta do feno de alfafa?",
            )
        )
        self.assertFalse(similar("Qual o preço?", "Qual a data?"))

    def test_grouped_split(self) -> None:
        items = all_items()
        groups = [[0, 1, 2]] + [[i] for i in range(3, len(items))]
        dev, test = split(items, groups)
        self.assertEqual(len(dev), 40)
        self.assertEqual(len(test), 20)
        self.assertEqual(split(items, groups), (dev, test))
        ids = {q.question_id for q in test}
        together = {items[i].question_id for i in groups[0]}
        self.assertTrue(together <= ids or not together & ids)

    def test_freeze_and_refuse_changes(self) -> None:
        items = all_items()
        groups = [[i] for i in range(len(items))]
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            manifest = freeze(out, items, groups, "corpus", "catalog")
            self.assertEqual(manifest["total"], 60)
            self.assertEqual(freeze(out, items, groups, "corpus", "catalog"), manifest)
            self.assertEqual(json.loads((out / "manifest.json").read_text()), manifest)
            items[0].reference_answer = "Alterado"
            with self.assertRaises(ValueError):
                freeze(out, items, groups, "corpus", "catalog")


if __name__ == "__main__":
    unittest.main()
