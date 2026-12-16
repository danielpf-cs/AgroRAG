"""Own provider clients and the verified engine for the lifetime of the service."""

import importlib
import os
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from agrorag.core.adapters import (
    OpenAIAdapter,
    QdrantRetriever,
    prepare_index,
    verify_collection,
)
from agrorag.core.config import FrozenConfig, load_config
from agrorag.core.engine import CoreEngine
from agrorag.core.schemas import QueryResult


class AnswerEngine(Protocol):
    def answer_sync(self, question: str) -> QueryResult: ...


@dataclass(frozen=True)
class Runtime:
    engine: AnswerEngine
    config: FrozenConfig
    points_verified: int
    probe: Callable[[], bool]


@contextmanager
def open_runtime() -> Iterator[Runtime]:
    """Verify the real collection once; hold clients open until shutdown."""
    root = Path(
        os.environ.get(
            "AGRO_RUNTIME_ROOT",
            str(Path.home() / ".local/share/agrorag/runtime-v1"),
        )
    )
    qdrant_url = os.environ.get("AGRO_QDRANT_URL", "http://localhost:6333")
    if not os.environ.get("OPENAI_API_KEY", "").strip():
        raise RuntimeError("OPENAI_API_KEY must be set before startup")
    config = load_config(root)
    index, points = prepare_index(root, config)
    qdrant = importlib.import_module("qdrant_client")
    openai = importlib.import_module("openai")
    with (
        closing(qdrant.QdrantClient(url=qdrant_url, timeout=30)) as db,
        closing(openai.OpenAI(max_retries=0, timeout=120)) as provider,
    ):
        verify_collection(db, config, points)
        adapter = OpenAIAdapter(provider, config)
        engine = CoreEngine(
            config,
            index,
            adapter,
            QdrantRetriever(db, config, points),
            adapter,
        )
        total = len(points)

        def probe() -> bool:
            # Cheap live check; full vector verification happens at startup.
            return bool(
                db.collection_exists(config.collection)
                and db.count(collection_name=config.collection, exact=True).count == total
            )

        yield Runtime(engine, config, total, probe)
