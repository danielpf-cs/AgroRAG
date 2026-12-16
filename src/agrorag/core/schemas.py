"""Public request and response models for CLI, HTTP and future agents."""

from typing import Literal

from pydantic import BaseModel, Field


class Source(BaseModel):
    chunk_id: str
    document_id: str
    pages: list[int]
    rank: int
    rrf_score: float


class CitationView(BaseModel):
    chunk_id: str
    document_id: str
    pages: list[int]
    quote: str


class ClaimView(BaseModel):
    text: str
    citations: list[CitationView]


class TokenUsage(BaseModel):
    embedding_input: int = 0
    generation_input: int = 0
    generation_output: int = 0


class QueryResult(BaseModel):
    trace_id: str
    config_sha256: str
    status: Literal["answered", "insufficient_evidence", "invalid_response"]
    reason: str = ""
    claims: list[ClaimView] = Field(default_factory=list)
    sources: list[Source] = Field(default_factory=list)
    structural_errors: list[str] = Field(default_factory=list)
    model: str
    response_id: str | None = None
    usage: TokenUsage = Field(default_factory=TokenUsage)
    latency_ms: dict[str, float] = Field(default_factory=dict)
