"""Dependency-injected retrieval and grounded generation orchestration."""

import asyncio
from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from time import perf_counter
from typing import Any, Protocol
from uuid import uuid4

from agrorag.core.config import FrozenConfig
from agrorag.core.schemas import CitationView, ClaimView, QueryResult, Source, TokenUsage
from agrorag.generation.answer_evaluator import Answer, context_for, validate
from agrorag.retrieval.embedding_engine import verify_vector
from agrorag.retrieval.rrf_evaluator import rrf
from agrorag.retrieval.sparse_evaluator import BM25Index


@dataclass(frozen=True)
class Generation:
    answer: Answer
    actual_model: str
    response_id: str
    input_tokens: int
    output_tokens: int


class Embedder(Protocol):
    def embed(self, question: str) -> tuple[list[float], int]: ...


class DenseRetriever(Protocol):
    def rank(self, vector: list[float], depth: int) -> list[tuple[str, float]]: ...


class Generator(Protocol):
    def generate(self, question: str, context: list[dict[str, Any]]) -> Generation: ...


class CoreEngine:
    def __init__(
        self,
        config: FrozenConfig,
        index: BM25Index,
        embedder: Embedder,
        dense: DenseRetriever,
        generator: Generator,
        stage_observer: Callable[[str], AbstractContextManager[None]] | None = None,
    ) -> None:
        self.config = config
        self.index = index
        self.embedder = embedder
        self.dense = dense
        self.generator = generator
        self.stage_observer = stage_observer

    def stage(self, name: str) -> AbstractContextManager[None]:
        if self.stage_observer is None:
            return nullcontext()
        return self.stage_observer(name)

    async def answer(self, question: str) -> QueryResult:
        """Run the synchronous adapters off the event loop."""
        return await asyncio.to_thread(self.answer_sync, question)

    def answer_sync(self, question: str) -> QueryResult:
        if not question.strip() or len(question) > 4000:
            raise ValueError("Question must contain 1 to 4000 characters")
        trace_id = str(uuid4())
        start = perf_counter()
        cfg = self.config
        with self.stage("embedding"):
            vector, embedding_tokens = self.embedder.embed(question)
            verify_vector(vector, cfg.dimensions)
        embedded = perf_counter()
        with self.stage("retrieval"):
            dense = self.dense.rank(vector, cfg.candidate_depth)
            sparse = self.index.rank(question, cfg.candidate_depth)
            ranked = rrf(
                [cid for cid, _ in dense],
                [cid for cid, _ in sparse],
                dense_weight=cfg.dense_weight,
                sparse_weight=cfg.sparse_weight,
                rank_constant=cfg.rank_constant,
            )
            context = context_for(self.index.chunks, ranked, cfg.top_k)
            by_id = {c["chunk_id"]: c for c in context}
            sources = [
                Source(
                    chunk_id=cid,
                    document_id=by_id[cid]["document_id"],
                    pages=by_id[cid]["pages"],
                    rank=rank,
                    rrf_score=score,
                )
                for rank, (cid, score) in enumerate(ranked[: cfg.top_k], 1)
            ]
        retrieved = perf_counter()
        if not context:
            raise RuntimeError("Unexpected empty retrieval")
        with self.stage("generation"):
            generation = self.generator.generate(question, context)
        generated = perf_counter()
        with self.stage("validation"):
            answer = generation.answer
            errors = validate(answer, context)
            claims = []
            if not errors:
                claims = [
                    ClaimView(
                        text=claim.text,
                        citations=[
                            CitationView(
                                chunk_id=c.chunk_id,
                                document_id=by_id[c.chunk_id]["document_id"],
                                pages=by_id[c.chunk_id]["pages"],
                                quote=c.quote,
                            )
                            for c in claim.citations
                        ],
                    )
                    for claim in answer.claims
                ]
        end = perf_counter()
        return QueryResult(
            trace_id=trace_id,
            config_sha256=cfg.config_sha256,
            status="invalid_response" if errors else answer.status,
            reason="Falha na validação estrutural." if errors else answer.reason,
            claims=claims,
            sources=sources,
            structural_errors=errors,
            model=generation.actual_model,
            response_id=generation.response_id,
            usage=TokenUsage(
                embedding_input=embedding_tokens,
                generation_input=generation.input_tokens,
                generation_output=generation.output_tokens,
            ),
            latency_ms={
                "embedding": (embedded - start) * 1000,
                "retrieval": (retrieved - embedded) * 1000,
                "generation": (generated - retrieved) * 1000,
                "validation": (end - generated) * 1000,
                "total": (end - start) * 1000,
            },
        )
