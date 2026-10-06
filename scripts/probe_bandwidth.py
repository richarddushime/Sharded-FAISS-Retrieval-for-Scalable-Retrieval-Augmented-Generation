"""
probe_bandwidth.py — aggregate streaming read bandwidth versus process count.

Each MPI rank repeatedly scans its own 192 MiB float32 array (far larger than
any cache level, so every pass streams from DRAM) with FAISS's SIMD inner-product
kernel, the same routine exact search spends its time in. The aggregate rate
over r ranks is the memory ceiling that distributed-memory parallelism on one
host has to share.

    for r in 1 2 4 6 8 10; do mpirun --bind-to none -np $r python scripts/probe_bandwidth.py; done
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np


def main() -> None:
    import faiss
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    rank, ranks = comm.Get_rank(), comm.Get_size()
    faiss.omp_set_num_threads(1)
    d, n = 384, (192 << 20) // (384 * 4)
    rng = np.random.default_rng(rank)
    x = rng.standard_normal((n, d), dtype=np.float32)
    q = rng.standard_normal((1, d), dtype=np.float32)
    flat = faiss.IndexFlatIP(d)
    flat.add(x)
    del x
    flat.search(q, 1)
    passes = 10
    comm.Barrier()
    t0 = time.perf_counter()
    for _ in range(passes):
        flat.search(q, 1)
    dt = comm.allreduce(time.perf_counter() - t0, op=MPI.MAX)
    if rank == 0:
        gbs = ranks * passes * n * d * 4 / dt / 1e9
        row = {"ranks": ranks, "aggregate_gb_s": gbs, "per_rank_gb_s": gbs / ranks}
        print(json.dumps(row), flush=True)
        if len(sys.argv) > 1:
            with Path(sys.argv[1]).open("a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
