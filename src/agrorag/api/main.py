"""FastAPI service: localhost development, one concurrent paid query, no gold data."""

import json
import logging
from collections.abc import AsyncIterator, Callable
from contextlib import AbstractContextManager, asynccontextmanager
from threading import BoundedSemaphore
from time import perf_counter
from uuid import uuid4

from fastapi import FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from agrorag.api.runtime import Runtime, open_runtime
from agrorag.api.schemas import (
    ErrorResponse,
    HealthResponse,
    PublicConfig,
    QueryRequest,
    ReadinessResponse,
)
from agrorag.core.schemas import QueryResult

logger = logging.getLogger("uvicorn.error")


def event(name: str, **fields: object) -> None:
    logger.info(json.dumps({"event": name, **fields}, ensure_ascii=False))


def error(
    code: str,
    message: str,
    request_id: str,
    status: int,
    *,
    retry_after: str | None = None,
) -> JSONResponse:
    headers = {"X-Request-ID": request_id}
    if retry_after is not None:
        headers["Retry-After"] = retry_after
    return JSONResponse(
        status_code=status,
        content=ErrorResponse(code=code, message=message, request_id=request_id).model_dump(),
        headers=headers,
    )


def create_app(
    runtime_factory: Callable[[], AbstractContextManager[Runtime]] = open_runtime,
) -> FastAPI:
    """Inject a runtime factory to test endpoints without external API calls."""

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        try:
            with runtime_factory() as runtime:
                application.state.runtime = runtime
                application.state.slots = BoundedSemaphore(1)
                event(
                    "runtime_ready",
                    config_sha256=runtime.config.config_sha256,
                    points_verified=runtime.points_verified,
                )
                try:
                    yield
                finally:
                    application.state.runtime = None
                    event("runtime_stopping")
        except Exception as exc:
            # Avoid provider error bodies or API keys in server logs.
            raise RuntimeError(f"Runtime lifecycle failed: {type(exc).__name__}") from None

    application = FastAPI(
        title="AgroRAG API",
        version="1.0.0",
        description="Consulta técnica fundamentada no corpus congelado AgroRAG V1.",
        lifespan=lifespan,
    )

    @application.exception_handler(RequestValidationError)
    async def invalid_request(_request: Request, _exc: RequestValidationError) -> JSONResponse:
        return error(
            "invalid_request",
            "Envie apenas question: texto de 1 a 4000 caracteres não vazio.",
            str(uuid4()),
            422,
        )

    @application.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse()

    @application.get(
        "/ready",
        response_model=ReadinessResponse,
        responses={503: {"model": ReadinessResponse}},
    )
    def ready(request: Request, response: Response) -> ReadinessResponse:
        runtime: Runtime | None = request.app.state.runtime
        accessible = False
        if runtime is not None:
            try:
                accessible = runtime.probe()
            except Exception:
                accessible = False
        if not accessible:
            response.status_code = 503
        return ReadinessResponse(
            status="ready" if accessible else "not_ready",
            points_verified_at_startup=runtime.points_verified if runtime else 0,
            qdrant_reachable_and_count_matches=accessible,
        )

    @application.get("/v1/config", response_model=PublicConfig)
    def active_config(request: Request) -> PublicConfig:
        runtime: Runtime = request.app.state.runtime
        return PublicConfig.from_frozen(runtime.config)

    @application.post(
        "/v1/query",
        response_model=QueryResult,
        responses={
            422: {"model": ErrorResponse},
            429: {"model": ErrorResponse},
            502: {"model": QueryResult | ErrorResponse},
            503: {"model": ErrorResponse},
        },
    )
    def query(
        body: QueryRequest,
        request: Request,
        response: Response,
    ) -> QueryResult | JSONResponse:
        # A synchronous endpoint runs in FastAPI's worker pool. Hold the
        # semaphore inside that worker until the SDK calls actually complete.
        request_id = str(uuid4())
        runtime: Runtime | None = request.app.state.runtime
        if runtime is None:
            return error("not_ready", "Motor indisponível.", request_id, 503)
        slots: BoundedSemaphore = request.app.state.slots
        if not slots.acquire(blocking=False):
            return error(
                "busy",
                "Outra consulta está em execução.",
                request_id,
                429,
                retry_after="2",
            )
        started = perf_counter()
        try:
            result = runtime.engine.answer_sync(body.question)
        except Exception as exc:
            event(
                "query_failed",
                request_id=request_id,
                error_type=type(exc).__name__,
                elapsed_ms=round((perf_counter() - started) * 1000, 2),
            )
            return error("upstream_failure", "Falha na execução da consulta.", request_id, 502)
        finally:
            slots.release()
        response.headers["X-Request-ID"] = request_id
        event(
            "query_completed",
            request_id=request_id,
            trace_id=result.trace_id,
            status=result.status,
            config_sha256=result.config_sha256,
            latency_ms=result.latency_ms,
            usage=result.usage.model_dump(),
        )
        if result.status == "invalid_response":
            response.status_code = 502
        return result

    return application


app = create_app()
