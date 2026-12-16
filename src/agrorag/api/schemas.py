"""HTTP contracts; validate inputs without exposing prompts or API credentials."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from agrorag.core.config import FrozenConfig


class QueryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    question: str = Field(min_length=1, max_length=4000)

    @field_validator("question")
    @classmethod
    def nonblank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Question cannot be blank")
        return value


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    service: str = "AgroRAG"
    version: str = "1.0.0"


class ReadinessResponse(BaseModel):
    status: Literal["ready", "not_ready"]
    points_verified_at_startup: int
    qdrant_reachable_and_count_matches: bool


class PublicConfig(BaseModel):
    config_sha256: str
    strategy: str
    collection: str
    embedding_model: str
    dimensions: int
    generation_model: str
    dense_weight: float
    sparse_weight: float
    candidate_depth: int
    rank_constant: int
    top_k: int
    max_output_tokens: int
    reasoning_effort: str
    max_chunk_tokens: int = 512
    overlap: int = 64
    mmr_enabled: bool = False
    reranker_enabled: bool = False

    @classmethod
    def from_frozen(cls, cfg: FrozenConfig) -> "PublicConfig":
        return cls(
            config_sha256=cfg.config_sha256,
            strategy=cfg.strategy,
            collection=cfg.collection,
            embedding_model=cfg.embedding_model,
            dimensions=cfg.dimensions,
            generation_model=cfg.generation_model,
            dense_weight=cfg.dense_weight,
            sparse_weight=cfg.sparse_weight,
            candidate_depth=cfg.candidate_depth,
            rank_constant=cfg.rank_constant,
            top_k=cfg.top_k,
            max_output_tokens=cfg.max_output_tokens,
            reasoning_effort=cfg.reasoning_effort,
        )


class ErrorResponse(BaseModel):
    code: str
    message: str
    request_id: str
