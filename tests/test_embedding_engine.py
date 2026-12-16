"""Offline tests for content caching, batch limits, validation, and export."""

import json
import tempfile
import unittest
from pathlib import Path

from agrorag.retrieval.chunking_engine import digest
from agrorag.retrieval.embedding_engine import (
    MODEL,
    BatchResult,
    Input,
    batches,
    export,
    generate,
    read_cache,
    verify_vector,
)


def fixture() -> dict[str, Input]:
    return {digest(t): Input(digest(t), t, len(t)) for t in ("a", "bb", "ccc")}


class TestEmbeddingEngine(unittest.TestCase):
    def test_batch_limits(self) -> None:
        work = list(fixture().values())
        groups = batches(work, 2, token_limit=3)
        self.assertEqual([len(g) for g in groups], [2, 1])
        self.assertTrue(all(sum(x.tokens for x in g) <= 3 for g in groups))

    def test_cache_resume(self) -> None:
        calls: list[list[str]] = []

        def backend(texts: list[str]) -> BatchResult:
            calls.append(texts)
            return BatchResult([[1.0, 0.5] for _ in texts], sum(map(len, texts)), MODEL)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            first, _ = generate(
                fixture(), path, "corpus", backend, batch_size=2, max_batches=1, dimensions=2
            )
            self.assertEqual(len(first), 2)
            second, _ = generate(fixture(), path, "corpus", backend, batch_size=2, dimensions=2)
            self.assertEqual(len(second), 3)
            third, tokens = generate(fixture(), path, "corpus", backend, dimensions=2)
            self.assertEqual(second, third)
            self.assertEqual(tokens, 0)
            self.assertEqual(len(calls), 2)
            self.assertEqual(read_cache(path, "corpus", 2)[1], 6)

    def test_bad_vector_refused(self) -> None:
        for vector in ([1.0], [0.0, 0.0], [float("nan"), 1.0]):
            with self.assertRaises(ValueError):
                verify_vector(vector, 2)

    def test_incomplete_api_batch_not_saved(self) -> None:
        def backend(texts: list[str]) -> BatchResult:
            return BatchResult([], 0, MODEL)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            with self.assertRaises(ValueError):
                generate(fixture(), path, "corpus", backend, dimensions=2)
            self.assertEqual(list(path.glob("*.json")), [])

    def test_cache_integrity(self) -> None:
        def backend(texts: list[str]) -> BatchResult:
            return BatchResult([[1.0, 2.0] for _ in texts], 6, MODEL)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            generate(fixture(), path, "corpus", backend, dimensions=2)
            file = next(path.glob("*.json"))
            data = json.loads(file.read_text())
            data["records"][0]["embedding"][0] = 42.0
            file.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                read_cache(path, "corpus", 2)

    def test_exports_same_content_for_distinct_chunks(self) -> None:
        chunks = {
            "fixed": [
                {"chunk_id": "a", "text": "Same text", "token_count": 2},
                {"chunk_id": "b", "text": "Same text", "token_count": 2},
            ]
        }
        manifests = {
            "fixed": {
                "corpus_sha256": "corpus",
                "catalog_sha256": "catalog",
                "sha256": "chunk-hash",
                "max_tokens": 512,
                "overlap": 64,
            }
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            export(
                root,
                chunks,
                manifests,
                {digest("Same text"): [1.0, 2.0]},
                root / "cache",
                dimensions=2,
            )
            out = next(root.rglob("vectors.jsonl"))
            rows = [json.loads(line) for line in out.read_text().splitlines()]
            self.assertEqual([r["chunk_id"] for r in rows], ["a", "b"])
            self.assertEqual(rows[0]["embedding"], rows[1]["embedding"])
            self.assertNotIn("text", rows[0])
            self.assertEqual(
                json.loads(out.with_name("manifest.json").read_text())["unique_texts"], 1
            )


if __name__ == "__main__":
    unittest.main()
