"""
build_index.py — offline corpus embedding + sharded FAISS index construction.

Parallelism during the offline build phase
───────────────────────────────────────────
  Data parallelism (inter-shard):
      All S shard indexes are built in parallel using a ThreadPoolExecutor.
      Each thread owns one shard: same build algorithm (train + add) on a
      disjoint vector partition → data parallelism across shards.

  Intra-node (OpenMP):
      Each FAISS build call (index.train, index.add) uses FAISS's internal
      OpenMP threads for vectorised distance computation.
      Controlled by --omp-threads.
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

import numpy as np

from sharded_faiss.config import BuildConfig, IndexConfig
from sharded_faiss.embed.encoder import Encoder
from sharded_faiss.index.faiss_factory import build_index, save_index, set_faiss_threads
from sharded_faiss.io import read_jsonl
from sharded_faiss.shard.partition import hash_partition
from sharded_faiss.shard.storage import ShardStore


def _build_one_shard(
    shard: int,
    mask: np.ndarray,
    ids: np.ndarray,
    vectors: np.ndarray,
    rows: list[dict],
    out_root: Path,
    cfg: BuildConfig,
) -> str:
    """Build and save a single shard index. Runs in a worker thread."""
    if cfg.index.omp_threads:
        set_faiss_threads(cfg.index.omp_threads)

    shard_dir = out_root / f"shard_{shard:04d}"
    store = ShardStore(shard_dir=shard_dir)
    shard_rows = [rows[i] for i in np.flatnonzero(mask)]
    store.write(ids=ids[mask], vectors=vectors[mask], meta_rows=shard_rows)

    index = build_index(cfg.index, vectors[mask], ids=ids[mask])
    save_index(index, shard_dir / "faiss.index", cfg.index)
    n = int(mask.sum())
    return f"shard {shard:04d}: n={n} → {shard_dir}"


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Embed corpus and build per-shard FAISS indexes (parallel)"
    )
    ap.add_argument("--input-jsonl", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True, help="Output root directory")
    ap.add_argument("--model", type=str, default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--index-kind", type=str, default="ivf_flat",
                    choices=["flat", "ivf_flat", "hnsw_flat", "ivf_pq"])
    ap.add_argument("--dim", type=int, default=384)
    ap.add_argument("--metric", type=str, default="ip", choices=["ip", "l2"])
    ap.add_argument("--nlist", type=int, default=4096)
    ap.add_argument("--nprobe", type=int, default=16)
    ap.add_argument("--omp-threads", type=int, default=0,
                    help="FAISS OpenMP threads per shard build (0 = FAISS default)")
    ap.add_argument("--no-parallel-build", dest="parallel_build", action="store_false",
                    default=True, help="Disable parallel shard index building")
    args = ap.parse_args()

    out_root: Path = args.out
    out_root.mkdir(parents=True, exist_ok=True)

    idx_cfg = IndexConfig(
        kind=args.index_kind,
        dim=args.dim,
        metric=args.metric,
        nlist=args.nlist,
        nprobe=args.nprobe,
        omp_threads=(None if args.omp_threads == 0 else int(args.omp_threads)),
    )
    cfg = BuildConfig(
        input_jsonl=args.input_jsonl,
        output_dir=out_root,
        model_name=args.model,
        batch_size=args.batch_size,
        shard_count=args.shards,
        index=idx_cfg,
        parallel_build=args.parallel_build,
    )
    (out_root / "build_config.json").write_text(
        json.dumps(asdict(cfg), default=str, indent=2), encoding="utf-8"
    )

    # Embed corpus (single-threaded; GPU/CPU batched)
    rows = read_jsonl(cfg.input_jsonl)
    ids = np.array([int(r["id"]) for r in rows], dtype=np.int64)
    texts = [str(r["text"]) for r in rows]

    print(f"Embedding {len(texts)} documents with {cfg.model_name} ...")
    enc = Encoder(model_name=cfg.model_name)
    vectors = enc.encode_texts(texts, batch_size=cfg.batch_size)
    if vectors.shape[1] != cfg.index.dim:
        raise ValueError(f"encoder dim {vectors.shape[1]} != cfg dim {cfg.index.dim}")

    shard_ids = hash_partition(ids, cfg.shard_count)

    # Build shard indexes — in parallel (data parallelism) or sequentially
    if cfg.parallel_build and cfg.shard_count > 1:
        print(
            f"Building {cfg.shard_count} shard indexes in parallel "
            f"(ThreadPoolExecutor, {cfg.shard_count} workers) ..."
        )
        with ThreadPoolExecutor(max_workers=cfg.shard_count) as ex:
            futs = {
                ex.submit(
                    _build_one_shard,
                    shard,
                    shard_ids == shard,
                    ids,
                    vectors,
                    rows,
                    out_root,
                    cfg,
                ): shard
                for shard in range(cfg.shard_count)
            }
            for fut in as_completed(futs):
                print("Built", fut.result())
    else:
        for shard in range(cfg.shard_count):
            mask = shard_ids == shard
            msg = _build_one_shard(shard, mask, ids, vectors, rows, out_root, cfg)
            print("Built", msg)

    print(f"Done. Index root: {out_root}")


if __name__ == "__main__":
    main()
