import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

from agrorag.core.adapters import OpenAIAdapter, verify_collection
from agrorag.core.config import FrozenConfig, load_config
from agrorag.core.engine import CoreEngine, Generation
from agrorag.generation.answer_evaluator import Answer
from agrorag.retrieval.chunking_engine import compact, digest
from agrorag.retrieval.qdrant_indexer import Point
from agrorag.retrieval.sparse_evaluator import BM25Index


def config() -> FrozenConfig:
    return FrozenConfig(prompt="Frozen prompt", dimensions=2)


def chunk(cid: str, text: str) -> dict[str, Any]:
    return {"chunk_id": cid, "text": text, "document_id": "DOC-001", "pages": [3]}


def valid_answer(cid: str = "a") -> Answer:
    return Answer.model_validate(
        {
            "status": "answered",
            "reason": "",
            "claims": [{"text": "A resposta.", "citations": [{"chunk_id": cid, "quote": "solo"}]}],
        }
    )


class FakeProviders:
    def __init__(self, answer: Answer) -> None:
        self.answer_value = answer
        self.context: list[dict[str, Any]] = []
        self.calls = 0

    def embed(self, question: str) -> tuple[list[float], int]:
        self.calls += 1
        return [1.0, 0.0], 2

    def rank(self, vector: list[float], depth: int) -> list[tuple[str, float]]:
        return [("b", 0.9), ("a", 0.8)]

    def generate(self, question: str, context: list[dict[str, Any]]) -> Generation:
        self.context = context
        return Generation(self.answer_value, "test-model", "test-id", 10, 5)


def engine(answer: Answer) -> tuple[CoreEngine, FakeProviders]:
    providers = FakeProviders(answer)
    index = BM25Index([chunk("a", "solo solo"), chunk("b", "boi")])
    return CoreEngine(config(), index, providers, providers, providers), providers


class CoreTests(unittest.TestCase):
    def test_fusion_citations_and_telemetry(self) -> None:
        runtime, providers = engine(valid_answer())
        result = asyncio.run(runtime.answer("solo"))
        self.assertEqual(result.status, "answered")
        self.assertEqual(result.sources[0].chunk_id, "a")
        self.assertEqual(result.claims[0].citations[0].pages, [3])
        self.assertEqual(result.usage.embedding_input, 2)
        self.assertEqual(result.usage.generation_output, 5)
        self.assertGreaterEqual(result.latency_ms["total"], result.latency_ms["generation"])
        self.assertEqual(set(providers.context[0]), {"chunk_id", "document_id", "pages", "text"})

    def test_invalid_citation_fails_closed(self) -> None:
        runtime, _ = engine(valid_answer("unknown"))
        result = runtime.answer_sync("solo")
        self.assertEqual(result.status, "invalid_response")
        self.assertFalse(result.claims)
        self.assertIn("unknown_chunk_id", result.structural_errors)

    def test_nonliteral_citation_fails_closed(self) -> None:
        answer = valid_answer("b")
        runtime, _ = engine(answer)
        self.assertIn("non_literal_quote", runtime.answer_sync("solo").structural_errors)

    def test_abstention(self) -> None:
        runtime, _ = engine(
            Answer(
                status="insufficient_evidence",
                reason="Faltam dados.",
                claims=[],
            )
        )
        self.assertEqual(runtime.answer_sync("solo").status, "insufficient_evidence")

    def test_empty_question_never_calls_api(self) -> None:
        runtime, providers = engine(valid_answer())
        with self.assertRaises(ValueError):
            runtime.answer_sync(" ")
        self.assertEqual(providers.calls, 0)

    def test_distinct_trace_ids(self) -> None:
        runtime, _ = engine(valid_answer())
        self.assertNotEqual(
            runtime.answer_sync("solo").trace_id,
            runtime.answer_sync("solo").trace_id,
        )

    def test_prompt_integrity(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            folder = root / "generation/frozen"
            folder.mkdir(parents=True)
            path = folder / "final_config_v1.json"
            value = {"generation_prompt": "Frozen prompt"}
            path.write_text(compact(value), encoding="utf-8")
            with (
                patch("agrorag.core.config.CONFIG_SHA", digest(compact(value))),
                patch("agrorag.core.config.PROMPT_SHA", digest("Frozen prompt")),
            ):
                self.assertEqual(load_config(root).prompt, "Frozen prompt")
                path.write_text('{"generation_prompt":"changed"}', encoding="utf-8")
                with self.assertRaises(ValueError):
                    load_config(root)


class AdapterTests(unittest.TestCase):
    def test_generation_uses_explicit_prompt_and_no_gold(self) -> None:
        calls: list[dict[str, Any]] = []

        def parse(**kwargs: Any) -> Any:
            calls.append(kwargs)
            return SimpleNamespace(
                status="completed",
                output_parsed=valid_answer(),
                model="test",
                id="x",
                usage=None,
            )

        client = SimpleNamespace(responses=SimpleNamespace(parse=parse))
        adapter = OpenAIAdapter(client, config())
        adapter.generate("solo", [chunk("a", "solo")])
        self.assertEqual(calls[0]["instructions"], "Frozen prompt")
        self.assertFalse(calls[0]["store"])
        self.assertEqual(set(json.loads(calls[0]["input"])), {"question", "context"})

    def test_incomplete_generation_is_error_not_abstention(self) -> None:
        client = SimpleNamespace(
            responses=SimpleNamespace(
                parse=lambda **_: SimpleNamespace(status="incomplete", output_parsed=None),
            )
        )
        with self.assertRaises(RuntimeError):
            OpenAIAdapter(client, config()).generate("solo", [])

    def test_readonly_collection_check(self) -> None:
        point = Point("a", [1.0, 0.0], {"chunk_id": "a"})
        record = SimpleNamespace(id="a", vector=[1.0, 0.0], payload=point.payload)
        vectors = SimpleNamespace(size=2, distance=SimpleNamespace(value="Cosine"))
        client = SimpleNamespace(
            collection_exists=lambda _: True,
            get_collection=lambda _: SimpleNamespace(
                config=SimpleNamespace(params=SimpleNamespace(vectors=vectors)),
            ),
            count=lambda **_: SimpleNamespace(count=1),
            retrieve=lambda **_: [record],
        )
        verify_collection(client, config(), [point])
        record.vector = [0.0, 1.0]
        with self.assertRaises(ValueError):
            verify_collection(client, config(), [point])
        record.vector = [1.0, 0.0]
        record.payload = {"chunk_id": "b"}
        with self.assertRaises(ValueError):
            verify_collection(client, config(), [point])


if __name__ == "__main__":
    unittest.main()
