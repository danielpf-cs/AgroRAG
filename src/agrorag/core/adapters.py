"""Read-only Qdrant and explicit-prompt OpenAI runtime adapters."""

import math
from pathlib import Path
from typing import Any

from agrorag.core.config import FrozenConfig
from agrorag.core.engine import Generation
from agrorag.generation.answer_evaluator import Answer, payload
from agrorag.retrieval.chunking_engine import read
from agrorag.retrieval.embedding_engine import verify_vector
from agrorag.retrieval.qdrant_indexer import Point, cosine, load_strategy
from agrorag.retrieval.rrf_evaluator import dense_rank
from agrorag.retrieval.sparse_evaluator import BM25Index, load_chunks


def prepare_index(
    root: Path,
    config: FrozenConfig,
) -> tuple[BM25Index, list[Point]]:
    frozen = read(root / "generation/frozen/final_config_v1.json")
    params = frozen["retrieval"]["params"]
    points, manifest = load_strategy(root, config.strategy, 512, 64)
    if any(params.get(k) != v for k, v in manifest.items()):
        raise ValueError("Index differs from frozen configuration")
    if manifest["collection"] != config.collection:
        raise ValueError("Unexpected collection")
    if read(root / "retrieval/indexes" / f"{config.collection}.json") != manifest:
        raise ValueError("Index manifest mismatch")
    chunks, cm = load_chunks(root, config.strategy, manifest)
    if cm["sha256"] != manifest["chunk_sha256"] or (
        {c["chunk_id"] for c in chunks} != {p.payload["chunk_id"] for p in points}
    ):
        raise ValueError("Dense/sparse corpus mismatch")
    return BM25Index(chunks, k1=1.2, b=0.75), points


def verify_collection(client: Any, config: FrozenConfig, points: list[Point]) -> None:
    """Check every vector direction and payload without modifying the database."""
    name = config.collection
    if not client.collection_exists(name):
        raise ValueError("Frozen collection not found")
    vectors = client.get_collection(name).config.params.vectors
    if (
        getattr(vectors, "size", None) != config.dimensions
        or getattr(getattr(vectors, "distance", None), "value", "").lower() != "cosine"
        or client.count(collection_name=name, exact=True).count != len(points)
    ):
        raise ValueError("Collection configuration or count mismatch")
    for start in range(0, len(points), 64):
        group = points[start : start + 64]
        records = client.retrieve(
            collection_name=name,
            ids=[p.point_id for p in group],
            with_payload=True,
            with_vectors=True,
        )
        stored = {str(r.id): r for r in records}
        if len(records) != len(group) or set(stored) != {p.point_id for p in group}:
            raise ValueError("Collection point IDs mismatch")
        for point in group:
            row = stored[point.point_id]
            if row.payload != point.payload or not isinstance(row.vector, list):
                raise ValueError("Collection payload mismatch")
            verify_vector(row.vector, config.dimensions)
            score = cosine(point.vector, row.vector)
            if not math.isfinite(score) or score < 1 - 1e-5:
                raise ValueError("Collection vector direction mismatch")


class QdrantRetriever:
    def __init__(self, client: Any, config: FrozenConfig, points: list[Point]) -> None:
        self.client = client
        self.config = config
        self.payloads = {p.point_id: p.payload for p in points}

    def rank(self, vector: list[float], depth: int) -> list[tuple[str, float]]:
        return dense_rank(
            self.client,
            self.config.collection,
            vector,
            self.payloads,
            depth,
        )


class OpenAIAdapter:
    def __init__(self, client: Any, config: FrozenConfig) -> None:
        self.client = client
        self.config = config

    def embed(self, question: str) -> tuple[list[float], int]:
        cfg = self.config
        response = self.client.embeddings.create(
            model=cfg.embedding_model,
            dimensions=cfg.dimensions,
            input=[question],
        )
        if (
            response.model != cfg.embedding_model
            or len(response.data) != 1
            or response.data[0].index != 0
        ):
            raise ValueError("Embedding response mismatch")
        vector: list[float] = response.data[0].embedding
        verify_vector(vector, cfg.dimensions)
        tokens = int(response.usage.prompt_tokens) if response.usage else 0
        return vector, tokens

    def generate(self, question: str, context: list[dict[str, Any]]) -> Generation:
        cfg = self.config
        response = self.client.responses.parse(
            model=cfg.generation_model,
            instructions=cfg.prompt,
            input=payload(question, context),
            text_format=Answer,
            store=False,
            max_output_tokens=cfg.max_output_tokens,
            reasoning={"effort": cfg.reasoning_effort},
        )
        if response.status != "completed" or response.output_parsed is None:
            raise RuntimeError("Generation incomplete or unparsed")
        return Generation(
            answer=Answer.model_validate(response.output_parsed),
            actual_model=response.model,
            response_id=response.id,
            input_tokens=int(response.usage.input_tokens) if response.usage else 0,
            output_tokens=int(response.usage.output_tokens) if response.usage else 0,
        )
