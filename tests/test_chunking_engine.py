"""Offline structural and source-span tests using an injected token counter."""

import unittest

from agrorag.retrieval.chunking_engine import (
    STRATEGIES,
    Unit,
    build_chunks,
    partition,
    render_table,
    walk,
)


def unit(
    eid: str,
    text: str,
    section: tuple[str, ...] = ("Chapter",),
    *,
    kind: str = "texts",
    orphan: bool = False,
    cells: tuple[tuple[int, int, int, int], ...] = (),
) -> Unit:
    return Unit(eid, "DOC-002", "a" * 64, (1,), text, "text", section, kind, orphan, cells)


class TestChunking(unittest.TestCase):
    def test_tree_reading_order(self) -> None:
        fixture = {
            "body": {"children": [{"$ref": "#/pictures/0"}, {"$ref": "#/texts/0"}]},
            "pictures": [{"children": [{"$ref": "#/groups/0"}]}],
            "groups": [{"children": [{"$ref": "#/texts/1"}]}],
            "texts": [{"text": "second"}, {"text": "first"}],
        }
        self.assertEqual(
            [(ref, pict) for ref, _, pict in walk(fixture)],
            [
                ("#/pictures/0", True),
                ("#/groups/0", True),
                ("#/texts/1", True),
                ("#/texts/0", False),
            ],
        )

    def test_partitions(self) -> None:
        items = [
            unit("a", "Paragraph"),
            unit("b", "Table", kind="tables"),
            unit("c", "Another paragraph"),
            unit("d", "New section", ("Other",)),
            unit("e", "Unlinked text", orphan=True),
        ]
        self.assertEqual([len(g) for g in partition(items, "fixed")], [4, 1])
        self.assertEqual([len(g) for g in partition(items, "hierarchical")], [3, 1, 1])
        self.assertEqual([len(g) for g in partition(items, "hybrid")], [1, 1, 1, 1, 1])

    def test_token_limit_traceability_coverage_and_determinism(self) -> None:
        units = [
            unit("a", "Nutrição e manejo de pastagem. " * 20),
            unit("b", "Outro capítulo: solo e fertilidade. " * 5, ("Other",)),
            unit("c", "Dados de uma tabela", ("Other",), kind="tables"),
        ]
        by_id = {u.evidence_id: u for u in units}
        for strategy in STRATEGIES:
            chunks = build_chunks(units, strategy, 64, 8, len)
            self.assertEqual(chunks, build_chunks(units, strategy, 64, 8, len))
            self.assertEqual({eid for c in chunks for eid in c["evidence_ids"]}, {"a", "b", "c"})
            for c in chunks:
                self.assertLessEqual(c["token_count"], 64)
                for s in c["evidence_spans"]:
                    original = by_id[s["evidence_id"]].text[s["start"] : s["end"]]
                    self.assertEqual(original, c["text"][s["chunk_start"] : s["chunk_end"]])

    def test_table_spans(self) -> None:
        cell = {
            "start_row_offset_idx": 1,
            "end_row_offset_idx": 2,
            "start_col_offset_idx": 2,
            "end_col_offset_idx": 3,
            "text": "25,5",
        }
        text, spans = render_table({"table_cells": [cell]})
        self.assertEqual(text[spans[0][0] : spans[0][1]], "25,5")
        chunks = build_chunks([unit("t", text, kind="tables", cells=spans)], "hybrid", 64, 8, len)
        self.assertEqual(chunks[0]["evidence_spans"][0]["table_cells"], [{"row": 1, "col": 2}])

    def test_orphan_is_not_mixed(self) -> None:
        items = [unit("a", "Normal"), unit("b", "Orphan", orphan=True), unit("c", "Normal 2")]
        chunks = build_chunks(items, "fixed", 64, 8, len)
        self.assertEqual(len(chunks), 3)
        self.assertTrue(all(len(c["evidence_ids"]) == 1 for c in chunks))

    def test_invalid_budget(self) -> None:
        with self.assertRaises(ValueError):
            build_chunks([unit("a", "Text")], "fixed", 16, 9, len)


if __name__ == "__main__":
    unittest.main()
