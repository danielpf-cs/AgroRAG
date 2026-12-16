"""Export only the files required by the frozen AgroRAG runtime."""

import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from agrorag.core.adapters import prepare_index
from agrorag.core.config import load_config

FILES = (
    "generation/frozen/final_config_v1.json",
    "evaluation/benchmark_v1/manifest.json",
    "retrieval/chunks/chunking-v1-hybrid-cl100k_base-512-64/manifest.json",
    "retrieval/chunks/chunking-v1-hybrid-cl100k_base-512-64/chunks.jsonl",
    "retrieval/embeddings/embedding-v1-hybrid-text-embedding-3-small-1536-512-64/manifest.json",
    "retrieval/embeddings/embedding-v1-hybrid-text-embedding-3-small-1536-512-64/vectors.jsonl",
    "retrieval/indexes/agrorag_hybrid_dce965abba6021e8c1db.json",
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = load_config(args.root)
    _, points = prepare_index(args.root, config)
    paths = [args.root / name for name in FILES]
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
    with ZipFile(args.output, "x", compression=ZIP_DEFLATED) as archive:
        for name, path in zip(FILES, paths, strict=True):
            archive.write(path, name)
    with ZipFile(args.output) as archive:
        if archive.testzip() is not None:
            raise ValueError("Export ZIP integrity check failed")
    print(f"Exported {len(points)} verified points: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
