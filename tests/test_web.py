"""Offline web shell and compatibility checks with current API."""

import unittest
from collections.abc import Iterator
from contextlib import contextmanager
from unittest.mock import patch

from fastapi.testclient import TestClient

from agrorag.api.main import create_app
from agrorag.api.runtime import Runtime
from agrorag.core.config import FrozenConfig
from agrorag.core.schemas import QueryResult
from agrorag.web.app import create_web_app, install_web


class Engine:
    def __init__(self) -> None:
        self.calls: list[str] = []

    def answer_sync(self, question: str) -> QueryResult:
        self.calls.append(question)
        return QueryResult(
            trace_id="test-trace",
            config_sha256="test",
            status="insufficient_evidence",
            reason="Sem evidências.",
            model="test",
        )


class WebTests(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = Engine()

        @contextmanager
        def runtime() -> Iterator[Runtime]:
            yield Runtime(self.engine, FrozenConfig(prompt="private"), 635, lambda: True)

        self.app = create_app(runtime)
        install_web(self.app)

    def test_shell_and_static_assets_without_paid_query(self) -> None:
        with TestClient(self.app) as client:
            page = client.get("/")
            self.assertEqual(page.status_code, 200)
            self.assertIn("AgroRAG", page.text)
            for control in ("toggle-theme", "toggle-sources", "filter-cited", "filter-all"):
                self.assertIn(f'id="{control}"', page.text)
            self.assertIn("connect-src 'self'", page.headers["Content-Security-Policy"])
            self.assertEqual(page.headers["Cache-Control"], "no-store")
            script = client.get("/ui/assets/app.js")
            self.assertEqual(script.status_code, 200)
            self.assertIn('fetch("/v1/query"', script.text)
            self.assertIn("URL.createObjectURL", script.text)
            self.assertNotIn("innerHTML", script.text)
            self.assertEqual(client.get("/ui/assets/styles.css").status_code, 200)
            self.assertEqual(self.engine.calls, [])

    def test_api_contract_unchanged(self) -> None:
        with TestClient(self.app) as client:
            self.assertEqual(client.get("/ready").status_code, 200)
            self.assertEqual(client.get("/v1/config").json()["top_k"], 5)
            self.assertEqual(client.get("/docs").status_code, 200)
            answer = client.post("/v1/query", json={"question": "solo"})
            self.assertEqual(answer.status_code, 200)
            self.assertEqual(answer.json()["status"], "insufficient_evidence")
            self.assertEqual(self.engine.calls, ["solo"])
            self.assertEqual(
                set(client.get("/openapi.json").json()["paths"]),
                {"/health", "/ready", "/v1/config", "/v1/query"},
            )

    def test_web_factory_reuses_observed_api(self) -> None:
        with patch(
            "agrorag.observability.app.create_observed_app", return_value=create_app()
        ) as factory:
            app = create_web_app()
        factory.assert_called_once_with()
        self.assertTrue(any(route.path == "/" for route in app.routes))


if __name__ == "__main__":
    unittest.main()
