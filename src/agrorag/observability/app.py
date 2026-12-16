"""API factory with operational telemetry; original local API remains available."""

from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from dataclasses import replace
from time import perf_counter

from fastapi import FastAPI, Request, Response

from agrorag.api.main import create_app
from agrorag.api.runtime import Runtime, open_runtime
from agrorag.core.engine import CoreEngine
from agrorag.observability.backends import create_telemetry
from agrorag.observability.instrumentation import ObservedEngine, stage_callback


def create_observed_app() -> FastAPI:
    telemetry, provider = create_telemetry()

    @contextmanager
    def runtime_factory() -> Iterator[Runtime]:
        try:
            with open_runtime() as runtime:
                if not isinstance(runtime.engine, CoreEngine):
                    raise TypeError("Expected CoreEngine")
                runtime.engine.stage_observer = stage_callback(telemetry)
                yield replace(runtime, engine=ObservedEngine(runtime.engine, telemetry))
        finally:
            provider.shutdown()

    app = create_app(runtime_factory)

    @app.middleware("http")
    async def observe_http(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        if request.method != "POST" or request.url.path != "/v1/query":
            return await call_next(request)
        start = perf_counter()
        http_status = "500"
        try:
            response = await call_next(request)
            http_status = str(response.status_code)
            return response
        finally:
            telemetry.http_request(http_status, perf_counter() - start)

    @app.get("/metrics", include_in_schema=False)
    def metrics() -> Response:
        data, content_type = telemetry.exposition()
        return Response(content=data, headers={"Content-Type": content_type})

    return app
