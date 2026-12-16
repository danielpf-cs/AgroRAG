"""Offline HTTP contract tests using fake providers."""

import unittest
from collections.abc import Iterator
from contextlib import contextmanager
from threading import Event, Thread
from typing import Literal

from fastapi.testclient import TestClient

from agrorag.api.main import create_app
from agrorag.api.runtime import Runtime
from agrorag.core.config import FrozenConfig
from agrorag.core.schemas import QueryResult

Status = Literal["answered", "insufficient_evidence", "invalid_response"]


class FakeEngine:
    def __init__(self) -> None:
        self.calls: list[str] = []
        self.status: Status = "answered"
        self.fail = False
        self.block = False
        self.entered = Event()
        self.release = Event()

    def answer_sync(self, question: str) -> QueryResult:
        self.calls.append(question)
        if self.block:
            self.entered.set()
            if not self.release.wait(5):
                raise RuntimeError("Test worker timed out")
        if self.fail:
            raise RuntimeError("secret provider error")
        return QueryResult(
            trace_id="trace-test",
            config_sha256=FrozenConfig(prompt="secret prompt").config_sha256,
            status=self.status,
            model="test-model",
        )


class APITests(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = FakeEngine()
        self.probe_ok = True
        self.starts = 0
        self.stops = 0

        @contextmanager
        def factory() -> Iterator[Runtime]:
            self.starts += 1
            try:
                yield Runtime(
                    self.engine,
                    FrozenConfig(prompt="secret prompt"),
                    635,
                    lambda: self.probe_ok,
                )
            finally:
                self.stops += 1

        self.app = create_app(factory)

    def test_lifecycle_and_health(self) -> None:
        self.assertEqual(self.starts, 0)
        with TestClient(self.app) as client:
            self.assertEqual(self.starts, 1)
            self.assertEqual(client.get("/health").json()["status"], "ok")
            self.assertEqual(client.get("/ready").json()["status"], "ready")
            self.assertEqual(client.get("/ready").json()["points_verified_at_startup"], 635)
            self.assertEqual(self.engine.calls, [])
            self.assertEqual(self.stops, 0)
        self.assertEqual(self.stops, 1)

    def test_readiness_detects_failure(self) -> None:
        with TestClient(self.app) as client:
            self.probe_ok = False
            response = client.get("/ready")
            self.assertEqual(response.status_code, 503)
            self.assertEqual(response.json()["status"], "not_ready")
            self.assertEqual(client.get("/health").status_code, 200)

    def test_config_hides_prompt(self) -> None:
        with TestClient(self.app) as client:
            response = client.get("/v1/config")
            self.assertEqual(response.status_code, 200)
            self.assertNotIn("secret prompt", response.text)
            self.assertNotIn("prompt", response.json())
            self.assertEqual(response.json()["top_k"], 5)
            self.assertEqual(response.json()["dense_weight"], 0.3)

    def test_query_contract_and_request_id(self) -> None:
        with TestClient(self.app) as client:
            response = client.post("/v1/query", json={"question": "Solo?"})
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()["trace_id"], "trace-test")
            self.assertEqual(response.json()["status"], "answered")
            self.assertTrue(response.headers["X-Request-ID"])
            self.assertEqual(self.engine.calls, ["Solo?"])

    def test_input_rejected_before_paid_query(self) -> None:
        with TestClient(self.app) as client:
            for body in (
                {},
                {"question": ""},
                {"question": " "},
                {"question": "x" * 4001},
                {"question": 1},
                {"question": "x", "top_k": 20},
            ):
                response = client.post("/v1/query", json=body)
                self.assertEqual(response.status_code, 422)
                self.assertEqual(response.json()["code"], "invalid_request")
                self.assertNotIn("input", response.json())
            self.assertEqual(self.engine.calls, [])

    def test_abstention_is_valid_domain_result(self) -> None:
        with TestClient(self.app) as client:
            self.engine.status = "insufficient_evidence"
            response = client.post("/v1/query", json={"question": "Solo?"})
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()["status"], "insufficient_evidence")

    def test_invalid_generation_is_bad_gateway(self) -> None:
        with TestClient(self.app) as client:
            self.engine.status = "invalid_response"
            response = client.post("/v1/query", json={"question": "Solo?"})
            self.assertEqual(response.status_code, 502)
            self.assertEqual(response.json()["status"], "invalid_response")
            self.assertEqual(response.json()["claims"], [])

    def test_provider_failure_sanitized_and_slot_released(self) -> None:
        with TestClient(self.app) as client:
            self.engine.fail = True
            response = client.post("/v1/query", json={"question": "Solo?"})
            self.assertEqual(response.status_code, 502)
            self.assertNotIn("secret provider error", response.text)
            self.engine.fail = False
            self.assertEqual(client.post("/v1/query", json={"question": "Solo?"}).status_code, 200)

    def test_busy_does_not_start_second_paid_query(self) -> None:
        with TestClient(self.app) as client:
            self.engine.block = True
            results: list[int] = []

            def first_query() -> None:
                results.append(client.post("/v1/query", json={"question": "Primeira"}).status_code)

            worker = Thread(target=first_query)
            worker.start()
            try:
                self.assertTrue(self.engine.entered.wait(3))
                second = client.post("/v1/query", json={"question": "Segunda"})
                self.assertEqual(second.status_code, 429)
                self.assertEqual(second.headers["Retry-After"], "2")
                self.assertEqual(self.engine.calls, ["Primeira"])
                self.assertEqual(client.get("/health").status_code, 200)
            finally:
                self.engine.release.set()
                worker.join(timeout=5)
            self.assertEqual(results, [200])

    def test_openapi_documents_routes(self) -> None:
        with TestClient(self.app) as client:
            schema = client.get("/openapi.json").json()
            self.assertEqual(set(schema["paths"]), {"/health", "/ready", "/v1/config", "/v1/query"})
            self.assertIn("502", schema["paths"]["/v1/query"]["post"]["responses"])
            self.assertEqual(client.get("/docs").status_code, 200)


if __name__ == "__main__":
    unittest.main()
