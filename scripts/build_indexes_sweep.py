"""Build one sharded index set per shard count with build_index.py.

    python scripts/build_indexes_sweep.py --input-jsonl data/scifact.jsonl --shards-list 1,2,4

Writes indexes/<dataset>/s<S>/ for each S.
"""
from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

from sharded_faiss.io import read_jsonl


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-jsonl", type=Path, required=True)
    ap.add_argument("--index-base", type=Path, default=Path("indexes"))
    ap.add_argument("--dataset", type=str, default="scifact")
    ap.add_argument("--shards-list", type=str, default="1,2,4")
    ap.add_argument("--index-kind", type=str, default="flat", choices=["flat", "ivf_flat", "hnsw_flat", "ivf_pq"])
    ap.add_argument("--dim", type=int, default=384)
    ap.add_argument("--metric", type=str, default="ip", choices=["ip", "l2"])
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--model", type=str, default="sentence-transformers/all-MiniLM-L6-v2")
    args = ap.parse_args()

    rows = read_jsonl(args.input_jsonl)
    if not rows or "id" not in rows[0] or "text" not in rows[0]:
        raise SystemExit("input-jsonl must contain objects with id and text")

    shards_list = [int(x.strip()) for x in args.shards_list.split(",") if x.strip()]
    for s in shards_list:
        out = args.index_base / args.dataset / f"s{s}"
        out.mkdir(parents=True, exist_ok=True)
        cmd = [
            ".venv/bin/python",
            "scripts/build_index.py",
            "--input-jsonl",
            str(args.input_jsonl),
            "--out",
            str(out),
            "--shards",
            str(s),
            "--index-kind",
            args.index_kind,
            "--dim",
            str(args.dim),
            "--metric",
            args.metric,
            "--batch-size",
            str(args.batch_size),
            "--model",
            args.model,
        ]
        print("Running:", " ".join(cmd))
        rc = subprocess.call(cmd)
        if rc != 0:
            raise SystemExit(rc)


if __name__ == "__main__":
    main()

