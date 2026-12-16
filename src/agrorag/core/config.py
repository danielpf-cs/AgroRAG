"""Load and verify the exact configuration selected on DEV."""

from dataclasses import dataclass
from pathlib import Path

from agrorag.retrieval.chunking_engine import compact, digest, read

CONFIG_SHA = "50ce3387170a19a6865a3ebd95bcf47ea97cccdefadc58d4c79c4e60c7c3953c"
PROMPT_SHA = "274019c1be8d0612456ada8ef54575a21ce229f6be93b04d08ba52cc6b389f1e"


@dataclass(frozen=True)
class FrozenConfig:
    prompt: str
    config_sha256: str = CONFIG_SHA
    strategy: str = "hybrid"
    collection: str = "agrorag_hybrid_dce965abba6021e8c1db"
    embedding_model: str = "text-embedding-3-small"
    dimensions: int = 1536
    generation_model: str = "gpt-6-luna"
    dense_weight: float = 0.3
    sparse_weight: float = 0.7
    candidate_depth: int = 50
    rank_constant: int = 60
    top_k: int = 5
    max_output_tokens: int = 2500
    reasoning_effort: str = "none"


def load_config(root: Path) -> FrozenConfig:
    config = read(root / "generation/frozen/final_config_v1.json")
    if digest(compact(config)) != CONFIG_SHA:
        raise ValueError("Frozen configuration checksum mismatch")
    prompt = config["generation_prompt"]
    if not isinstance(prompt, str) or digest(prompt) != PROMPT_SHA:
        raise ValueError("Frozen generation prompt checksum mismatch")
    return FrozenConfig(prompt=prompt)
