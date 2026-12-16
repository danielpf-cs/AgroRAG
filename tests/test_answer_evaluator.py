"""Offline tests for generation prompt boundaries and citation validation."""

import json
import unittest

from agrorag.generation.answer_evaluator import (
    Answer,
    Citation,
    Claim,
    choose_pilot,
    payload,
    validate,
)


class GenerationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.context = [
            {
                "chunk_id": "a",
                "document_id": "DOC-1",
                "pages": [2],
                "text": "Suplementação mineral\nreduz carência.",
            }
        ]

    def test_literal_citation(self) -> None:
        answer = Answer(
            status="answered",
            reason="",
            claims=[
                Claim(
                    text="Reduz carência.",
                    citations=[
                        Citation(chunk_id="a", quote="mineral reduz carência."),
                    ],
                )
            ],
        )
        self.assertEqual(validate(answer, self.context), [])

    def test_hallucinated_citation(self) -> None:
        answer = Answer(
            status="answered",
            reason="",
            claims=[
                Claim(
                    text="Teste",
                    citations=[
                        Citation(chunk_id="b", quote="mineral"),
                        Citation(chunk_id="a", quote="aumenta produtividade"),
                    ],
                )
            ],
        )
        self.assertEqual(validate(answer, self.context), ["unknown_chunk_id", "non_literal_quote"])

    def test_abstention(self) -> None:
        answer = Answer(status="insufficient_evidence", reason="Sem dados", claims=[])
        self.assertEqual(validate(answer, self.context), [])
        self.assertEqual(
            validate(Answer(status="answered", reason="", claims=[]), self.context),
            ["invalid_answer"],
        )

    def test_no_gold_fields(self) -> None:
        data = json.loads(payload("Pergunta?", self.context))
        self.assertEqual(set(data), {"question", "context"})
        self.assertEqual(data["context"], self.context)

    def test_pilot_by_type(self) -> None:
        rows = [
            {"question_id": "2", "question_type": "factual"},
            {"question_id": "1", "question_type": "factual"},
            {"question_id": "3", "question_type": "unanswerable"},
        ]
        self.assertEqual([r["question_id"] for r in choose_pilot(rows, False)], ["1", "3"])
        self.assertEqual(choose_pilot(rows, True), rows)
