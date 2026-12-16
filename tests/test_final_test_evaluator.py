"""Offline tests: immutable configuration, exact ranked context and cache isolation."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agrorag.generation import final_test_evaluator as final
from agrorag.retrieval.dense_evaluator import quote_support
from agrorag.retrieval.sparse_evaluator import BM25Index


class FinalTests(unittest.TestCase):
    def test_require_rejects_drift(self) -> None:
        final.require({"top_k": 5}, {"top_k": 5}, "test")
        with self.assertRaisesRegex(ValueError, "test mismatch"):
            final.require({"top_k": 10}, {"top_k": 5}, "test")

    def test_cache_reuses_same_request_only(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            calls: list[int] = []

            def generate() -> dict[str, int]:
                calls.append(1)
                return {"result": len(calls)}

            identity = {"stage": "gen", "input": "a"}
            self.assertEqual(final.cache_call(folder, identity, generate), ({"result": 1}, False))
            self.assertEqual(final.cache_call(folder, identity, generate), ({"result": 1}, True))
            second = {"stage": "judge", "input": "a"}
            self.assertEqual(final.cache_call(folder, second, generate), ({"result": 2}, False))
            self.assertEqual(len(calls), 2)

    def test_generator_only_gets_question_and_context(self) -> None:
        original = final.gen.PROMPT
        context = [{"text": "evidence", "chunk_id": "a"}]
        content = final.gen.payload("question", context)

        def fake_generate(client: object, model: str, body: str) -> dict[str, str]:
            self.assertEqual(model, "gpt-6-luna")
            self.assertEqual(final.gen.PROMPT, "frozen")
            self.assertEqual(set(json.loads(body)), {"question", "context"})
            return {"answer": "mock"}

        with patch.object(final.gen, "generate", side_effect=fake_generate):
            self.assertEqual(final.generate_frozen(None, content, "frozen"), {"answer": "mock"})
        self.assertEqual(final.gen.PROMPT, original)

    def test_prompt_restored_on_exception(self) -> None:
        original = final.gen.PROMPT
        with patch.object(final.gen, "generate", side_effect=RuntimeError("failure")):
            with self.assertRaises(RuntimeError):
                final.generate_frozen(None, "{}", "frozen")
        self.assertEqual(final.gen.PROMPT, original)

    def test_retrieval_matches_frozen_weighted_rrf(self) -> None:
        chunks = [
            {
                "chunk_id": key,
                "document_id": "doc",
                "pages": [1],
                "text": value,
                "evidence_spans": [
                    {
                        "evidence_id": key,
                        "start": 0,
                        "end": len(value),
                        "table_cells": [],
                    }
                ],
            }
            for key, value in [("a", "grama"), ("b", "sal mineral"), ("c", "agua")]
        ]
        index = BM25Index(chunks)
        row = {
            "question_id": "q",
            "question_type": "factual",
            "answerable": True,
            "question": "sal",
        }
        with patch.object(final, "dense_rank", return_value=[("a", 0.9), ("b", 0.8), ("c", 0.7)]):
            context, detail = final.retrieve(
                None,
                "test",
                {},
                index,
                row,
                [1.0],
                [quote_support("b", "sal mineral", "sal")],
            )
        self.assertEqual(context[0]["chunk_id"], "b")
        self.assertEqual(detail["recall_evidence_at_1"], 1.0)
        self.assertEqual(final.retrieval_summary([detail])["retrieval_all_evidence_at_5"], 1.0)

    def test_test_hash_is_fixed(self) -> None:
        self.assertEqual(len(final.TEST_SHA), 64)
        self.assertEqual(sum(final.TEST_TYPES.values()), 20)
        self.assertEqual(final.TEST_TYPES["unanswerable"], 2)
