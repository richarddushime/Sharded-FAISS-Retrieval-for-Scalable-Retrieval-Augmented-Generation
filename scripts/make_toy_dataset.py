"""Write a small synthetic corpus ({"id", "text"} JSONL of random keyword strings) for
quick runs without downloading a BEIR corpus.

    python scripts/make_toy_dataset.py --out data/toy.jsonl --n 2000
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

from sharded_faiss.io import write_jsonl


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True, help="Output JSONL path")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=123)
    args = ap.parse_args()

    rnd = random.Random(args.seed)
    vocab = [
        "hpc",
        "mpi",
        "openmp",
        "faiss",
        "retrieval",
        "rag",
        "latency",
        "throughput",
        "recall",
        "shard",
        "index",
        "ivf",
        "hnsw",
        "pq",
        "cluster",
        "network",
        "rtt",
        "rerank",
        "merge",
        "topk",
    ]

    rows = []
    for i in range(args.n):
        words = rnd.sample(vocab, k=rnd.randint(5, 11))
        rows.append({"id": i, "text": " ".join(words)})

    write_jsonl(args.out, rows)
    print(f"Wrote {len(rows)} docs to {args.out}")


if __name__ == "__main__":
    main()

