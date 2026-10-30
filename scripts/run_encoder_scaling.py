"""
run_encoder_scaling.py — data-parallel query encoding over MPI ranks.

The encoder dominates query time (Stage 1). This driver splits a fixed set of query
texts evenly over r ranks; each rank encodes its slice on the CPU with one torch
thread, and the time is taken between barriers after a warm-up, so the aggregate
rate is that of r independent encoder replicas. With --device mps (one rank) it
measures the single GPU for comparison; with --gpu-share f, rank 0 encodes the fraction
f on the GPU and the other ranks split the rest on the CPU.

    mpirun -np 4 python scripts/run_encoder_scaling.py --out results/raw/encoder_scaling.jsonl
    python scripts/run_encoder_scaling.py --device mps --out results/raw/encoder_scaling.jsonl

Ranks never import FAISS, so the torch/FAISS OpenMP-runtime conflict does not arise.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from pathlib import Path

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--meta", type=Path, default=Path("indexes/scifact/s4/shard_0000/meta.jsonl"))
    ap.add_argument("--queries", type=int, default=480, help="divisible by 1-6 ranks")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--gpu-share", type=float, default=0.0,
                    help="rank 0 encodes this fraction of the queries on the GPU (mps) and the "
                         "other ranks split the rest on the CPU (heterogeneous replicas)")
    ap.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--out", type=Path, default=Path("results/raw/encoder_scaling.jsonl"))
    args = ap.parse_args()

    import torch
    from mpi4py import MPI
    from sentence_transformers import SentenceTransformer

    comm = MPI.COMM_WORLD
    rank, ranks = comm.Get_rank(), comm.Get_size()
    torch.set_num_threads(1)

    lines = args.meta.read_text(encoding="utf-8").splitlines()
    rng = np.random.default_rng(123)
    texts = [json.loads(lines[i])["text"] for i in rng.choice(len(lines), args.queries, replace=False)]
    device = args.device
    if args.gpu_share > 0:
        # Static split: chosen from the measured per-device rates, the GPU share lets the
        # GPU and the CPU replicas finish at about the same time.
        n_gpu = round(args.queries * args.gpu_share)
        if rank == 0:
            mine, device = texts[:n_gpu], "mps"
        else:
            rest, w = texts[n_gpu:], ranks - 1
            mine = rest[(rank - 1) * len(rest) // w:rank * len(rest) // w]
    else:
        mine = texts[rank * args.queries // ranks:(rank + 1) * args.queries // ranks]

    model = SentenceTransformer(args.model, device=device,
                                cache_folder=str(Path.cwd() / ".cache" / "huggingface"))
    model.encode(mine[: args.batch], batch_size=args.batch)  # warm-up: weights, kernels

    walls = []
    for _ in range(args.reps):
        comm.Barrier()
        t0 = time.perf_counter()
        model.encode(mine, batch_size=args.batch, normalize_embeddings=True)
        if device == "mps":
            torch.mps.synchronize()
        walls.append(comm.allreduce(time.perf_counter() - t0, op=MPI.MAX))
    if rank != 0:
        return
    wall = statistics.median(walls)
    label = f"mps+{ranks - 1}cpu" if args.gpu_share > 0 else args.device
    row = {"device": label, "gpu_share": args.gpu_share, "ranks": ranks, "torch_threads_per_rank": 1,
           "queries": args.queries, "batch": args.batch, "wall_s": walls,
           "wall_median_s": wall, "ms_per_query": wall / args.queries * 1000,
           "loadavg_1m": os.getloadavg()[0]}
    with args.out.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")
    print(f"{label} ranks={ranks}  {row['ms_per_query']:.2f} ms/query "
          f"(aggregate)  walls={[round(w, 2) for w in walls]}", flush=True)


if __name__ == "__main__":
    main()
