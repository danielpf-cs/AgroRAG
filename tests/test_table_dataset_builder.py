"""Offline tests for table lookup generation and deterministic validation."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from agrorag.evaluation.dataset_builder import digest
from agrorag.evaluation.table_dataset_builder import (
    Cell,
    Question,
    TableData,
    TableEvidence,
    TableJudge,
    TableSource,
    Target,
    accepted,
    build,
    grid,
    load_sources,
    number,
    targets,
    valid_question,
)


def cell(
    row: int,
    col: int,
    text: str,
    *,
    col_span: int = 1,
    header: bool = False,
    row_header: bool = False,
) -> Cell:
    return Cell(
        start_row_offset_idx=row,
        end_row_offset_idx=row + 1,
        start_col_offset_idx=col,
        end_col_offset_idx=col + col_span,
        text=text,
        column_header=header,
        row_header=row_header,
    )


def sample() -> TableEvidence:
    return TableEvidence(
        evidence_id="table-test",
        document_id="DOC-002",
        source_sha256="a" * 64,
        batch_id="pages-00001-00010",
        pages=[2],
        element_ref="#/tables/0",
        table_data=TableData(
            num_rows=2,
            num_cols=3,
            table_cells=[
                cell(0, 0, "Categoria"),
                cell(0, 1, "Métrica (%)", col_span=2, header=True),
                cell(1, 0, "Exemplo", row_header=True),
                cell(1, 1, "20,0"),
                cell(1, 2, "—"),
            ],
        ),
    )


def judgment(*, grounded: bool = True) -> TableJudge:
    return TableJudge(
        correct_cell=True,
        unambiguous=True,
        unit_context=True,
        standalone=True,
        domain_relevant=True,
        no_answer_leak=True,
        grounded=grounded,
        justification="Synthetic test",
    )


class TestTableDatasetBuilder(unittest.TestCase):
    def test_grid_merged_cell(self) -> None:
        coverage = grid(sample().table_data)
        self.assertEqual(len(coverage), 6)
        self.assertEqual(coverage[0, 1], coverage[0, 2])

    def test_reject_overlapping_cell(self) -> None:
        data = sample().table_data
        data.table_cells.append(cell(0, 2, "Overlap"))
        with self.assertRaisesRegex(ValueError, "Overlapping"):
            grid(data)

    def test_reject_incomplete_grid(self) -> None:
        data = sample().table_data
        data.table_cells.pop()
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            grid(data)

    def test_target_and_unit(self) -> None:
        (target,) = targets(sample())
        self.assertEqual((target.row, target.col), (1, 1))
        self.assertEqual(target.value, "20,0")
        self.assertEqual(target.reference_answer, "20,0 (Métrica (%))")

    def test_numeric_filter(self) -> None:
        self.assertTrue(number("20,0"))
        self.assertTrue(number("14%"))
        self.assertFalse(number("10 a 20"))
        self.assertFalse(number("—"))

    def test_wrong_coordinates(self) -> None:
        (target,) = targets(sample())
        question = Question(
            question="Qual a métrica?",
            evidence_id=target.evidence_id,
            row=1,
            col=2,
        )
        self.assertFalse(valid_question(question, target))

    def test_reject_ungrounded_question(self) -> None:
        self.assertFalse(accepted(judgment(grounded=False)))

    def test_resume(self) -> None:
        table = sample()
        source = TableSource(table=table, captions=[], targets=targets(table))
        calls: list[str] = []

        def generate(s: TableSource, t: Target) -> tuple[Question, str]:
            calls.append(t.key)
            return Question(
                question="Qual a métrica percentual da categoria exemplo?",
                evidence_id=t.evidence_id,
                row=t.row,
                col=t.col,
            ), "synthetic"

        def evaluate(s: TableSource, t: Target, q: Question) -> tuple[TableJudge, str]:
            return judgment(), "synthetic"

        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            first = build([source], out, "corpus", "catalog", generate, evaluate)
            second = build([source], out, "corpus", "catalog", generate, evaluate)
            self.assertEqual(first, {"DOC-002": 1})
            self.assertEqual(second, first)
            self.assertEqual(len(calls), 1)

    def test_load_verified_table_and_exclude_flagged_pages(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for folder in ("evaluation", "manifests", "reports", "batch"):
                (root / folder).mkdir()
            table = sample()
            data = table.table_data.model_dump()
            original = {
                "self_ref": table.element_ref,
                "data": data,
                "prov": [{"page_no": 2}],
                "captions": [{"$ref": "#/texts/0"}],
            }
            artifact = root / "batch/document.json"
            artifact.write_text(
                json.dumps(
                    {
                        "tables": [original],
                        "texts": [{"self_ref": "#/texts/0", "text": "Legenda sintética"}],
                    }
                )
            )
            artifact_hash = hashlib.sha256(artifact.read_bytes()).hexdigest()
            table.batch_id = "batch"
            table.evidence_id = digest(f"{table.document_id}:{artifact_hash}:{table.element_ref}")

            def freeze(low_pages: list[int]) -> None:
                report = root / "reports/DOC-002_quality_v2.json"
                report.write_text(json.dumps({"low_text_pages": low_pages}))
                corpus = {
                    "documents": [
                        {
                            "document_id": table.document_id,
                            "source_sha256": table.source_sha256,
                            "quality_report_sha256": hashlib.sha256(
                                report.read_bytes()
                            ).hexdigest(),
                            "artifacts": [
                                {
                                    "path": "batch/document.json",
                                    "sha256": artifact_hash,
                                }
                            ],
                        }
                    ]
                }
                corpus["corpus_sha256"] = digest(json.dumps(corpus, sort_keys=True))
                (root / "manifests/corpus_v1.json").write_text(json.dumps(corpus))

            record = table.model_dump()
            record["type"] = "tables"
            (root / "evaluation/evidence_catalog_v1.jsonl").write_text(json.dumps(record))
            freeze([])
            sources, _, _ = load_sources(root)
            self.assertEqual(len(sources), 1)
            self.assertEqual(sources[0].captions, ["Legenda sintética"])
            freeze([2])
            sources, _, _ = load_sources(root)
            self.assertEqual(sources, [])


if __name__ == "__main__":
    unittest.main()
