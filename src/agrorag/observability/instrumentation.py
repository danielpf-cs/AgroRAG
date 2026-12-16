"""Observe actual stage execution without attaching questions, answers or prompts."""

import json
import logging
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager
from time import perf_counter
from typing import Protocol

from agrorag.core.schemas import QueryResult

logger = logging.getLogger("uvicorn.error")
STAGES = ("embedding", "retrieval", "generation", "validation")


class Engine(Protocol):
    def answer_sync(self, question: str) -> QueryResult: ...


class Span(Protocol):
    def set_attribute(self, key: str, value: str | int | float | bool) -> None: ...
    def trace_id(self) -> str: ...
    def mark_error(self) -> None: ...


class Telemetry(Protocol):
    def span(self, name: str) -> AbstractContextManager[Span]: ...
    def stage_duration(self, stage: str, seconds: float) -> None: ...
    def active(self, change: int) -> None: ...
    def outcome(self, status: str, seconds: float) -> None: ...
    def tokens(self, kind: str, count: int) -> None: ...
    def http_request(self, status: str, seconds: float) -> None: ...


@contextmanager
def observe_stage(telemetry: Telemetry, name: str) -> Iterator[None]:
    if name not in STAGES:
        raise ValueError("Unknown stage")
    start = perf_counter()
    with telemetry.span(f"rag.{name}") as span:
        try:
            yield
        except Exception:
            span.mark_error()
            raise
        finally:
            telemetry.stage_duration(name, perf_counter() - start)


class ObservedEngine:
    def __init__(self, engine: Engine, telemetry: Telemetry) -> None:
        self.engine = engine
        self.telemetry = telemetry

    def answer_sync(self, question: str) -> QueryResult:
        start = perf_counter()
        status = "upstream_failure"
        self.telemetry.active(1)
        try:
            with self.telemetry.span("rag.query") as span:
                try:
                    result = self.engine.answer_sync(question)
                    status = result.status
                    span.set_attribute("agrorag.trace_id", result.trace_id)
                    span.set_attribute("agrorag.config_sha256", result.config_sha256)
                    span.set_attribute("agrorag.status", status)
                    span.set_attribute("agrorag.model", result.model)
                    span.set_attribute("agrorag.source_count", len(result.sources))
                    span.set_attribute("agrorag.structural_errors", len(result.structural_errors))
                    for kind, count in result.usage.model_dump().items():
                        if count >= 0:
                            self.telemetry.tokens(kind, count)
                            span.set_attribute(f"agrorag.tokens.{kind}", count)
                    if status == "invalid_response":
                        span.mark_error()
                    logger.info(
                        json.dumps(
                            {
                                "event": "rag_trace",
                                "trace_id": result.trace_id,
                                "otel_trace_id": span.trace_id(),
                                "status": status,
                            }
                        )
                    )
                    return result
                except Exception:
                    span.mark_error()
                    logger.info(
                        json.dumps(
                            {
                                "event": "rag_trace",
                                "otel_trace_id": span.trace_id(),
                                "status": "upstream_failure",
                            }
                        )
                    )
                    raise
        finally:
            self.telemetry.active(-1)
            self.telemetry.outcome(status, perf_counter() - start)


def stage_callback(
    telemetry: Telemetry,
) -> Callable[[str], AbstractContextManager[None]]:
    def callback(name: str) -> AbstractContextManager[None]:
        return observe_stage(telemetry, name)

    return callback
