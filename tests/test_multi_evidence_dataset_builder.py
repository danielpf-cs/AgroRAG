"""Offline checks for pair sampling, evidence necessity and resume."""

import tempfile
import unittest
from pathlib import Path

from agrorag.evaluation.dataset_builder import Evidence
from agrorag.evaluation.multi_evidence_dataset_builder import (
    Candidate,
    Generated,
    Judge,
    Pair,
    QuestionType,
    Quote,
    approved,
    build,
    candidate_pairs,
    validate_candidate,
)


def evidence(eid: str, doc: str, page: int, text: str) -> Evidence:
    return Evidence(
        evidence_id=eid,
        document_id=doc,
        source_sha256="a" * 64,
        batch_id="pages-00001-00010",
        pages=[page],
        element_ref="#/texts/0",
        type="texts",
        label="text",
        text=text,
    )


def example() -> Pair:
    return Pair(
        a=evidence(
            "a",
            "DOC-002",
            2,
            "Manejo de pastagens e fertilidade do solo no sistema A.",
        ),
        b=evidence(
            "b",
            "DOC-017",
            3,
            "Manejo de pastagens e fertilidade do solo no sistema B.",
        ),
        score=0.5,
    )


def candidate(pair: Pair, kind: QuestionType = "comparative") -> Candidate:
    return Candidate(
        question=f"Como comparar os sistemas {pair.a.evidence_id} e {pair.b.evidence_id}?",
        reference_answer="Resposta sintética para teste.",
        question_type=kind,
        evidence_ids=[pair.a.evidence_id, pair.b.evidence_id],
        support_quotes=[
            Quote(evidence_id=pair.a.evidence_id, text=pair.a.text),
            Quote(evidence_id=pair.b.evidence_id, text=pair.b.text),
        ],
    )


def judgment(*, a_sufficient: bool = False, valid: bool = True) -> Judge:
    return Judge(
        grounded=True,
        complete=True,
        standalone=True,
        relevant=True,
        numeric_accuracy=True,
        a_alone_sufficient=a_sufficient,
        b_alone_sufficient=False,
        both_needed=True,
        type_valid=valid,
        quotes_support=True,
        justification="Synthetic test",
    )


class TestMultiEvidence(unittest.TestCase):
    def test_related_pair_deterministic(self) -> None:
        pair = example()
        other = evidence("c", "DOC-025", 1, "Fotografia microscópica de cristais.")
        first = candidate_pairs([pair.a, pair.b, other])
        second = candidate_pairs([other, pair.b, pair.a])
        self.assertEqual(first, second)
        self.assertEqual(len(first), 1)
        self.assertEqual({first[0].a.evidence_id, first[0].b.evidence_id}, {"a", "b"})

    def test_same_page_pair_excluded(self) -> None:
        pair = example()
        pair.b.document_id = pair.a.document_id
        pair.b.pages = pair.a.pages.copy()
        self.assertEqual(candidate_pairs([pair.a, pair.b]), [])

    def test_quote_matching(self) -> None:
        pair = example()
        item = candidate(pair)
        self.assertTrue(validate_candidate(item, pair, "comparative"))
        item.support_quotes[0].text = "Citação inexistente nesta fonte."
        self.assertFalse(validate_candidate(item, pair, "comparative"))

    def test_duplicate_reference_rejected(self) -> None:
        pair = example()
        item = candidate(pair)
        item.evidence_ids = ["a", "a"]
        self.assertFalse(validate_candidate(item, pair, "comparative"))

    def test_reject_single_evidence_sufficiency(self) -> None:
        self.assertFalse(approved(judgment(a_sufficient=True)))

    def test_reject_invalid_multi_hop(self) -> None:
        self.assertFalse(approved(judgment(valid=False)))

    def test_resume_and_no_evidence_reuse(self) -> None:
        pair = example()
        calls: list[str] = []

        def generate(p: Pair, kind: QuestionType) -> tuple[Generated, str]:
            calls.append(p.key)
            return Generated(items=[candidate(p, kind)]), "test"

        def evaluate(p: Pair, item: Candidate) -> tuple[Judge, str]:
            return judgment(), "test"

        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            first = build([pair], out, "corpus", "catalog", generate, evaluate)
            second = build([pair], out, "corpus", "catalog", generate, evaluate)
            self.assertEqual(first, {"comparative": 1})
            self.assertEqual(first, second)
            self.assertEqual(len(calls), 1)

    def test_exclude_prior_ids(self) -> None:
        pair = example()

        def generate(p: Pair, kind: QuestionType) -> tuple[Generated, str]:
            raise AssertionError("Should not call generator")

        def evaluate(p: Pair, item: Candidate) -> tuple[Judge, str]:
            raise AssertionError("Should not call evaluator")

        with tempfile.TemporaryDirectory() as directory:
            counts = build(
                [pair],
                Path(directory),
                "corpus",
                "catalog",
                generate,
                evaluate,
                prior_ids={"a"},
            )
            self.assertEqual(counts, {})


if __name__ == "__main__":
    unittest.main()
