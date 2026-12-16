"""Offline index identity tests and an optional real in-memory Qdrant integration."""

import importlib.util
import unittest
from typing import Any

from agrorag.retrieval.chunking_engine import digest
from agrorag.retrieval.qdrant_indexer import (
    collection_name,
    cosine,
    index_points,
    join_points,
)


def fixture() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    chunks = [
        {
            "chunk_id": str(i),
            "text": f"Text {i}",
            "chunking_strategy": "fixed",
            "evidence_ids": [f"e{i}"],
            "pages": [i + 1],
        }
        for i in range(2)
    ]
    vectors = [
        {"chunk_id": str(i), "text_sha256": digest(f"Text {i}"), "embedding": vector}
        for i, vector in enumerate(([1.0, 0.0], [0.0, 1.0]))
    ]
    return chunks, vectors


class TestIndexer(unittest.TestCase):
    def test_stable_ids_and_metadata(self) -> None:
        chunks, vectors = fixture()
        points = join_points(
            chunks,
            vectors,
            strategy="fixed",
            corpus_hash="a",
            chunk_hash="b",
            vector_hash="c",
            dimensions=2,
        )
        other = join_points(
            chunks,
            list(reversed(vectors)),
            strategy="fixed",
            corpus_hash="a",
            chunk_hash="b",
            vector_hash="c",
            dimensions=2,
        )
        self.assertEqual(points, other)
        self.assertEqual(points[0].payload["evidence_ids"], ["e0"])
        self.assertEqual(points[0].vector, [1.0, 0.0])
        self.assertNotEqual(points[0].point_id, points[1].point_id)

    def test_collection_name_changes_with_vectors(self) -> None:
        self.assertNotEqual(collection_name("fixed", "a", "b"), collection_name("fixed", "a", "c"))

    def test_mismatched_text_hash(self) -> None:
        chunks, vectors = fixture()
        vectors[0]["text_sha256"] = "wrong"
        with self.assertRaises(ValueError):
            join_points(
                chunks,
                vectors,
                strategy="fixed",
                corpus_hash="a",
                chunk_hash="b",
                vector_hash="c",
                dimensions=2,
            )

    def test_missing_vector(self) -> None:
        chunks, vectors = fixture()
        with self.assertRaises(ValueError):
            join_points(
                chunks,
                vectors[:1],
                strategy="fixed",
                corpus_hash="a",
                chunk_hash="b",
                vector_hash="c",
                dimensions=2,
            )

    def test_cosine(self) -> None:
        self.assertAlmostEqual(cosine([2.0, 0.0], [1.0, 0.0]), 1.0)
        self.assertAlmostEqual(cosine([2.0, 0.0], [0.0, 1.0]), 0.0)

    @unittest.skipUnless(importlib.util.find_spec("qdrant_client"), "qdrant-client unavailable")
    def test_real_local_index_twice(self) -> None:
        from qdrant_client import QdrantClient

        chunks, vectors = fixture()
        points = join_points(
            chunks,
            vectors,
            strategy="fixed",
            corpus_hash="a",
            chunk_hash="b",
            vector_hash="c",
            dimensions=2,
        )
        client = QdrantClient(":memory:")
        try:
            self.assertAlmostEqual(index_points(client, "test", points, 2), 1.0)
            self.assertAlmostEqual(index_points(client, "test", points, 2), 1.0)
            self.assertEqual(client.count("test", exact=True).count, 2)
        finally:
            client.close()


if __name__ == "__main__":
    unittest.main()
