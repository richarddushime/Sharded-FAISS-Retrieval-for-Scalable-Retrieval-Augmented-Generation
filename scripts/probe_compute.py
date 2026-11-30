"""
probe_compute.py — compute ceilings for the roofline of the retrieval kernels.

Runs FAISS's exhaustive inner-product search on a database small enough to stay in
cache (2,048 vectors, 3 MiB as float32, 0.75 MiB as 8-bit codes), so the rate is set
by arithmetic and decoding rather than by DRAM. The float kernel gives the compute
ceiling for IVF-Flat and Flat, the 8-bit scalar-quantised kernel the ceiling for
IVF-SQ8. Useful work is counted as 2*d flops per scored vector for both.

    python scripts/probe_compute.py results/raw/compute_probe.json
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0].strip())
    ap.add_argument("out", nargs="?", type=Path, help="write the rows as JSON here")
    args = ap.parse_args()

    import faiss

    d, n_db, n_q = 384, 2048, 4096
    rng = np.random.default_rng(0)
    db = rng.standard_normal((n_db, d), dtype=np.float32)
    q = rng.standard_normal((n_q, d), dtype=np.float32)
    # Above 20 queries per call FAISS would use BLAS (Apple AMX); the probe measures
    # the same OpenMP kernels as the scaling runs.
    faiss.cvar.distance_compute_blas_threshold = 1 << 30

    flat = faiss.IndexFlatIP(d)
    flat.add(db)
    sq8 = faiss.IndexScalarQuantizer(d, faiss.ScalarQuantizer.QT_8bit, faiss.METRIC_INNER_PRODUCT)
    sq8.train(db)
    sq8.add(db)

    rows = []
    for name, index in (("float32", flat), ("sq8", sq8)):
        for threads in (1, 10):
            faiss.omp_set_num_threads(threads)
            index.search(q[:120], 10)
            best = float("inf")
            for _ in range(5):
                t0 = time.perf_counter()
                for i in range(0, n_q, 120):
                    index.search(q[i:i + 120], 10)
                best = min(best, time.perf_counter() - t0)
            gflops = 2 * d * n_db * n_q / best / 1e9
            rows.append({"kernel": name, "threads": threads, "gflop_s": gflops,
                         "ns_per_element": best / (n_db * n_q * d) * 1e9 * threads})
            print(rows[-1], flush=True)
    if args.out:
        args.out.write_text(json.dumps({"rows": rows}, indent=2) + "\n")


if __name__ == "__main__":
    main()
