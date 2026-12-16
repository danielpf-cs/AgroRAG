"""Test operational instrumentation without OpenAI or running containers."""

import importlib
import unittest
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any
from unittest.mock import patch

from fastapi.testclient import TestClient

from agrorag.api.runtime import Runtime
from agrorag.core.config import FrozenConfig
from agrorag.core.engine import CoreEngine, Generation
from agrorag.generation.answer_evaluator import Answer
from agrorag.observability.app import create_observed_app
from agrorag.observability.backends import OperationalTelemetry
from agrorag.observability.instrumentation import (
    STAGES,
    ObservedEngine,
    stage_callback,
)
from agrorag.retrieval.sparse_evaluator import BM25Index


class FakeSpan:
    def __init__(self, name: str) -> None:
        self.name = name
        self.attributes: dict[str, object] = {}
        self.error = False

    def set_attribute(self, key: str, value: str | int | float | bool) -> None:
        self.attributes[key] = value

    def trace_id(self) -> str:
        return "0123456789abcdef0123456789abcdef"

    def mark_error(self) -> None:
        self.error = True


class FakeTelemetry:
    def __init__(self) -> None:
        self.spans: list[FakeSpan] = []
        self.durations: list[tuple[str, float]] = []
        self.changes: list[int] = []
        self.outcomes: list[str] = []
        self.token_counts: dict[str, int] = {}
        self.http_statuses: list[str] = []

    @contextmanager
    def span(self, name: str) -> Iterator[FakeSpan]:
        span = FakeSpan(name)
        self.spans.append(span)
        yield span

    def stage_duration(self, stage: str, seconds: float) -> None:
        self.durations.append((stage, seconds))

    def active(self, change: int) -> None:
        self.changes.append(change)

    def outcome(self, status: str, seconds: float) -> None:
        self.outcomes.append(status)

    def tokens(self, kind: str, count: int) -> None:
        self.token_counts[kind] = count

    def http_request(self, status: str, seconds: float) -> None:
        self.http_statuses.append(status)

    def exposition(self) -> tuple[bytes, str]:
        return b"agrorag_queries_inflight 0\n", "text/plain"


class FakeProviders:
    def __init__(self, fail: bool = False) -> None:
        self.fail = fail

    def embed(self, question: str) -> tuple[list[float], int]:
        return [1.0, 0.0], 3

    def rank(self, vector: list[float], depth: int) -> list[tuple[str, float]]:
        return [("a", 0.9)]

    def generate(self, question: str, context: list[dict[str, Any]]) -> Generation:
        if self.fail:
            raise RuntimeError("private provider error")
        return Generation(
            Answer.model_validate(
                {
                    "status": "answered",
                    "reason": "",
                    "claims": [{"text": "solo", "citations": [{"chunk_id": "a", "quote": "solo"}]}],
                }
            ),
            "test-model",
            "test-id",
            8,
            4,
        )


def make_engine(fail: bool = False) -> CoreEngine:
    config = FrozenConfig(prompt="private prompt", dimensions=2)
    providers = FakeProviders(fail)
    index = BM25Index([{"chunk_id": "a", "text": "solo", "document_id": "D", "pages": [1]}])
    return CoreEngine(config, index, providers, providers, providers)


class InstrumentationTests(unittest.TestCase):
    def test_all_stages_measured_and_answer_unchanged(self) -> None:
        core = make_engine()
        baseline = core.answer_sync("private question")
        sink = FakeTelemetry()
        core.stage_observer = stage_callback(sink)
        result = ObservedEngine(core, sink).answer_sync("private question")
        self.assertEqual(result.claims, baseline.claims)
        self.assertEqual(result.sources, baseline.sources)
        self.assertEqual(result.status, baseline.status)
        self.assertEqual([s.name for s in sink.spans], ["rag.query", *[f"rag.{s}" for s in STAGES]])
        self.assertEqual([s for s, _ in sink.durations], list(STAGES))
        self.assertTrue(all(value >= 0 for _, value in sink.durations))
        self.assertEqual(sink.changes, [1, -1])
        self.assertEqual(sink.outcomes, ["answered"])
        self.assertEqual(sink.token_counts["generation_output"], 4)
        self.assertEqual(sink.spans[0].attributes["agrorag.trace_id"], result.trace_id)
        self.assertNotIn("private", repr([s.attributes for s in sink.spans]))

    def test_failure_marks_real_stage_and_clears_inflight(self) -> None:
        sink = FakeTelemetry()
        core = make_engine(fail=True)
        core.stage_observer = stage_callback(sink)
        with self.assertRaises(RuntimeError):
            ObservedEngine(core, sink).answer_sync("private question")
        self.assertEqual([s for s, _ in sink.durations], ["embedding", "retrieval", "generation"])
        self.assertTrue(sink.spans[-1].error)
        self.assertTrue(sink.spans[0].error)
        self.assertEqual(sink.changes, [1, -1])
        self.assertEqual(sink.outcomes, ["upstream_failure"])

    def test_observed_api_counts_http_even_validation_errors(self) -> None:
        sink = FakeTelemetry()
        core = make_engine()
        closed: list[bool] = []

        class Provider:
            def shutdown(self) -> None:
                closed.append(True)

        @contextmanager
        def runtime() -> Iterator[Runtime]:
            yield Runtime(core, core.config, 1, lambda: True)

        with (
            patch("agrorag.observability.app.create_telemetry", return_value=(sink, Provider())),
            patch("agrorag.observability.app.open_runtime", runtime),
            TestClient(create_observed_app()) as client,
        ):
            self.assertEqual(client.get("/metrics").status_code, 200)
            self.assertEqual(client.post("/v1/query", json={}).status_code, 422)
            self.assertEqual(client.post("/v1/query", json={"question": "solo"}).status_code, 200)
            self.assertEqual(sink.http_statuses, ["422", "200"])
            self.assertEqual(sink.outcomes, ["answered"])
        self.assertEqual(closed, [True])

    def test_actual_otel_parentage_and_prometheus_metrics_when_installed(self) -> None:
        try:
            prometheus = importlib.import_module("prometheus_client")
            sdk = importlib.import_module("opentelemetry.sdk.trace")
            export = importlib.import_module("opentelemetry.sdk.trace.export")
            memory = importlib.import_module(
                "opentelemetry.sdk.trace.export.in_memory_span_exporter",
            )
            status = importlib.import_module("opentelemetry.trace")
        except ModuleNotFoundError:
            self.skipTest("OpenTelemetry/Prometheus dependencies not installed")
        provider = sdk.TracerProvider()
        exporter = memory.InMemorySpanExporter()
        provider.add_span_processor(export.SimpleSpanProcessor(exporter))
        telemetry = OperationalTelemetry(
            provider.get_tracer("test"),
            prometheus.CollectorRegistry(),
            prometheus,
            status,
        )
        try:
            core = make_engine()
            core.stage_observer = stage_callback(telemetry)
            ObservedEngine(core, telemetry).answer_sync("private question")
            spans = exporter.get_finished_spans()
            root = next(s for s in spans if s.name == "rag.query")
            self.assertEqual(len(spans), 5)
            for child in spans:
                if child.name != "rag.query":
                    self.assertEqual(child.parent.span_id, root.context.span_id)
                    self.assertEqual(child.context.trace_id, root.context.trace_id)
            metrics, _ = telemetry.exposition()
            self.assertIn(b'agrorag_queries_total{outcome="answered"} 1.0', metrics)
            self.assertIn(b'agrorag_tokens_total{kind="generation_output"} 4.0', metrics)
            self.assertNotIn(b"private", metrics)
        finally:
            provider.shutdown()


if __name__ == "__main__":
    unittest.main()
