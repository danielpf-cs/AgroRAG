"""Offline tests for evidence selection, judging and resume behavior."""

import tempfile
import unittest
from pathlib import Path

from agrorag.evaluation.dataset_builder import (
    Candidate,
    Evidence,
    Generated,
    Judge,
    approved,
    build,
    select_evidence,
    validate_candidate,
)


def evidence(eid: str = "e1", text: str = "Conteúdo técnico sobre manejo. " * 10) -> Evidence:
    return Evidence(
        evidence_id=eid,
        document_id="DOC-002",
        source_sha256="a" * 64,
        batch_id="pages-00001-00010",
        pages=[1],
        element_ref="#/texts/0",
        type="texts",
        label="text",
        text=text,
    )


def judge(quote: str = "Conteúdo técnico sobre manejo.", substantive: bool = True) -> Judge:
    return Judge(
        substantive_evidence=substantive,
        faithfulness=True,
        answerability=True,
        relevance=True,
        clarity=True,
        completeness=True,
        numerical_accuracy=True,
        evidence_quote=quote,
        justification="Synthetic fixture",
    )


class TestDatasetBuilder(unittest.TestCase):
    def test_evidence_selection(self) -> None:
        valid = evidence()
        short = evidence("short", "12")
        self.assertEqual(
            select_evidence([valid.model_dump(), short.model_dump()]),
            [valid],
        )

    def test_reject_bibliography_even_with_valid_quote(self) -> None:
        self.assertFalse(approved(judge(substantive=False), evidence()))

    def test_reject_nonexistent_quote(self) -> None:
        self.assertFalse(approved(judge("Inventado"), evidence()))

    def test_valid_quote(self) -> None:
        self.assertTrue(approved(judge(), evidence()))

    def test_candidate_reference(self) -> None:
        candidate = Candidate(
            question="Qual conceito?",
            reference_answer="Resposta.",
            evidence_id="wrong",
            question_type="factual",
        )
        self.assertFalse(validate_candidate(candidate, evidence(), "factual"))

    def test_resume_and_pilot_exclusion(self) -> None:
        calls: list[str] = []

        def generate(source, kind):
            calls.append(source.evidence_id)
            return Generated(
                questions=[
                    Candidate(
                        question=f"Pergunta {source.evidence_id}?",
                        reference_answer="Resposta.",
                        evidence_id=source.evidence_id,
                        question_type=kind,
                    )
                ]
            ), "test"

        def evaluate(source, candidate):
            return judge(), "test"

        sources = [
            evidence("pilot", "Conteúdo técnico sobre manejo. " * 10 + " piloto"),
            evidence("e1"),
        ]
        pilot = [{"evidence_id": "pilot", "question": "Pergunta de piloto?"}]
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            first = build(sources, pilot, out, "corpus", "catalog", generate, evaluate)
            second = build(sources, pilot, out, "corpus", "catalog", generate, evaluate)
            self.assertEqual(first, {("DOC-002", "factual"): 1})
            self.assertEqual(second, first)
            self.assertEqual(calls, ["e1"])


if __name__ == "__main__":
    unittest.main()
