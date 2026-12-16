"""OpenTelemetry OTLP tracing and Prometheus pull metrics."""

import importlib
import os
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from agrorag.observability.instrumentation import STAGES

BUCKETS = (0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 20, 60, 180, 300)
OUTCOMES = ("answered", "insufficient_evidence", "invalid_response", "upstream_failure")
TOKEN_KINDS = ("embedding_input", "generation_input", "generation_output")


class OTelSpan:
    def __init__(self, span: Any, status: Any) -> None:
        self.span = span
        self.status = status

    def set_attribute(self, key: str, value: str | int | float | bool) -> None:
        self.span.set_attribute(key, value)

    def trace_id(self) -> str:
        return format(self.span.get_span_context().trace_id, "032x")

    def mark_error(self) -> None:
        self.span.set_status(self.status.Status(self.status.StatusCode.ERROR))


class OperationalTelemetry:
    def __init__(self, tracer: Any, registry: Any, prometheus: Any, status: Any) -> None:
        self.tracer = tracer
        self.registry = registry
        self.prometheus = prometheus
        self.status = status
        self.requests = prometheus.Counter(
            "agrorag_http_requests_total",
            "POST /v1/query responses",
            ["status"],
            registry=registry,
        )
        self.http_latency = prometheus.Histogram(
            "agrorag_http_request_duration_seconds",
            "POST /v1/query server latency",
            buckets=BUCKETS,
            registry=registry,
        )
        self.queries = prometheus.Counter(
            "agrorag_queries_total",
            "Engine query outcomes",
            ["outcome"],
            registry=registry,
        )
        self.query_latency = prometheus.Histogram(
            "agrorag_query_duration_seconds",
            "Engine latency",
            buckets=BUCKETS,
            registry=registry,
        )
        self.stage_latency = prometheus.Histogram(
            "agrorag_stage_duration_seconds",
            "Actual stage latency",
            ["stage"],
            buckets=BUCKETS,
            registry=registry,
        )
        self.token_count = prometheus.Counter(
            "agrorag_tokens_total",
            "Reported token usage",
            ["kind"],
            registry=registry,
        )
        self.inflight = prometheus.Gauge(
            "agrorag_queries_inflight",
            "Active engine queries",
            registry=registry,
        )
        for stage in STAGES:
            self.stage_latency.labels(stage)
        for outcome in OUTCOMES:
            self.queries.labels(outcome)
        for kind in TOKEN_KINDS:
            self.token_count.labels(kind)

    @contextmanager
    def span(self, name: str) -> Iterator[OTelSpan]:
        # Disable automatic exception messages/stack traces: provider errors may contain data.
        with self.tracer.start_as_current_span(
            name,
            record_exception=False,
            set_status_on_exception=False,
        ) as span:
            yield OTelSpan(span, self.status)

    def stage_duration(self, stage: str, seconds: float) -> None:
        self.stage_latency.labels(stage).observe(seconds)

    def active(self, change: int) -> None:
        if change > 0:
            self.inflight.inc(change)
        else:
            self.inflight.dec(-change)

    def outcome(self, status: str, seconds: float) -> None:
        self.queries.labels(status).inc()
        self.query_latency.observe(seconds)

    def tokens(self, kind: str, count: int) -> None:
        self.token_count.labels(kind).inc(count)

    def http_request(self, status: str, seconds: float) -> None:
        self.requests.labels(status).inc()
        self.http_latency.observe(seconds)

    def exposition(self) -> tuple[bytes, str]:
        return self.prometheus.generate_latest(self.registry), self.prometheus.CONTENT_TYPE_LATEST


def create_telemetry() -> tuple[OperationalTelemetry, Any]:
    prometheus = importlib.import_module("prometheus_client")
    resources = importlib.import_module("opentelemetry.sdk.resources")
    sdk = importlib.import_module("opentelemetry.sdk.trace")
    export = importlib.import_module("opentelemetry.sdk.trace.export")
    otlp = importlib.import_module("opentelemetry.exporter.otlp.proto.http.trace_exporter")
    status = importlib.import_module("opentelemetry.trace")
    provider = sdk.TracerProvider(
        resource=resources.Resource.create(
            {
                "service.name": "agrorag",
                "service.version": "1.0.0",
            }
        )
    )
    endpoint = os.environ.get(
        "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT",
        "http://127.0.0.1:4318/v1/traces",
    )
    provider.add_span_processor(
        export.BatchSpanProcessor(
            otlp.OTLPSpanExporter(endpoint=endpoint, timeout=5),
        )
    )
    registry = prometheus.CollectorRegistry()
    telemetry = OperationalTelemetry(
        provider.get_tracer("agrorag.runtime"),
        registry,
        prometheus,
        status,
    )
    return telemetry, provider
