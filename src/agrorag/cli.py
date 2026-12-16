"""Run the DEV-selected AgroRAG engine locally."""

import argparse
import asyncio
import importlib
import json
import os
import sys
from contextlib import closing
from pathlib import Path

from agrorag.core.adapters import OpenAIAdapter, QdrantRetriever, prepare_index, verify_collection
from agrorag.core.config import load_config
from agrorag.core.engine import CoreEngine


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--qdrant-url", default="http://localhost:6333")
    parser.add_argument("--check", action="store_true", help="No OpenAI calls")
    parser.add_argument("--question")
    args = parser.parse_args()
    if args.check == (args.question is not None):
        parser.error("Provide exactly one of --check or --question")
    stage = "startup"
    try:
        config = load_config(args.root)
        index, points = prepare_index(args.root, config)
        qdrant = importlib.import_module("qdrant_client")
        stage = "Qdrant verification"
        with closing(qdrant.QdrantClient(url=args.qdrant_url, timeout=30)) as client:
            verify_collection(client, config, points)
            if args.check:
                print(
                    json.dumps(
                        {
                            "status": "ready",
                            "config_sha256": config.config_sha256,
                            "collection": config.collection,
                            "points_verified": len(points),
                            "openai_calls": 0,
                        },
                        indent=2,
                    )
                )
                return 0
            stage = "OpenAI setup"
            if not os.environ.get("OPENAI_API_KEY"):
                print("OPENAI_API_KEY is missing", file=sys.stderr)
                return 1
            openai = importlib.import_module("openai")
            with closing(openai.OpenAI(max_retries=0, timeout=120)) as api:
                adapter = OpenAIAdapter(api, config)
                engine = CoreEngine(
                    config,
                    index,
                    adapter,
                    QdrantRetriever(client, config, points),
                    adapter,
                )
                stage = "query"
                result = asyncio.run(engine.answer(args.question))
                print(result.model_dump_json(indent=2))
                return 2 if result.status == "invalid_response" else 0
    except Exception as exc:
        # Avoid printing provider error bodies, credentials or user content.
        print(f"{stage} failed: {type(exc).__name__}", file=sys.stderr)
        if isinstance(exc, FileNotFoundError):
            print(f"Missing file: {exc.filename}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
