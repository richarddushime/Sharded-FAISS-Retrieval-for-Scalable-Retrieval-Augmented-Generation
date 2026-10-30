"""
run_scaling.py — strong-scaling benchmark of the parallel retrieval kernel.

Measures the time to answer a fixed workload of Q pre-encoded queries over the
whole corpus (coarse assignment, inverted-list scan, global top-k merge) on
p = ranks x threads processing elements:

    pure OpenMP : mpirun -np 1 ... --threads t        (shared memory only)
    pure MPI    : mpirun -np r ... --threads 1        (distributed memory only)
    hybrid      : mpirun -np r ... --threads t        (r ranks x t threads)

Decomposition (two-phase distributed IVF). One IVF quantizer is trained on the
full corpus; rank i owns the documents with id mod r == i and a contiguous
1/r slice of the centroids. Per query micro-batch:

    1. rank 0 broadcasts the batch                                   (Bcast)
    2. every rank scores the batch against its centroid slice        (data ||)
    3. local top-nprobe cells are exchanged and merged on every rank (Allgather)
    4. every rank scans the chosen cells, restricted to its documents (data ||)
    5. shard top-k lists go to rank 0, which merges them             (Gather)

Both compute phases are divided exactly by r, so total work does not depend on
the rank count, and the probed cells are exactly those the unsharded index would
probe, so the result is identical to the sequential search for every r. With one
rank and one thread the program is the sequential baseline and T(1)/T(p) is a
classical strong-scaling speedup.

Two simpler decompositions were rejected after measurement
(results/raw/scaling_ivf_flat_independent_shards.jsonl): independent per-shard
quantizers with nlist/r cells and nprobe/r probes keep work constant but lose
recall (0.95 -> 0.80 at r=8), while replicating the full quantizer on every
rank keeps recall but multiplies the coarse phase, 39% of sequential IVF-Flat
search time, by r.

Queries are corpus embeddings sampled with a fixed seed, matching the other
drivers; no encoder is loaded, so torch never enters these processes.

Typical use (see scripts/run_scaling_sweep.sh):
    mpirun --bind-to none -np 2 python scripts/run_scaling.py --kind ivf_sq8 --threads 4
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import time
from pathlib import Path

import numpy as np

from sharded_faiss.index.faiss_factory import _effective_nlist
from sharded_faiss.merge.topk import merge_topk_batch


def _empty_index(kind: str, d: int, nlist: int):
    import faiss

    if kind == "flat":
        return faiss.IndexIDMap2(faiss.IndexFlatIP(d))
    quantizer = faiss.IndexFlatIP(d)
    if kind == "ivf_flat":
        return faiss.IndexIVFFlat(quantizer, d, nlist, faiss.METRIC_INNER_PRODUCT)
    if kind == "ivf_sq8":
        return faiss.IndexIVFScalarQuantizer(
            quantizer, d, nlist, faiss.ScalarQuantizer.QT_8bit, faiss.METRIC_INNER_PRODUCT
        )
    raise ValueError(f"unknown kind {kind}")


def _trained_template(comm, rank: int, kind: str, vecs_all, nlist: int, cache: Path):
    """Train once on the full corpus so every rank count shares one quantizer."""
    import faiss

    path = cache / f"{kind}_nlist{nlist}_trained.index"
    if rank == 0 and not path.exists():
        index = _empty_index(kind, vecs_all.shape[1], nlist)
        if kind != "flat":
            index.train(np.ascontiguousarray(vecs_all, dtype=np.float32))
        path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(index, str(path))
    comm.Barrier()
    return faiss.read_index(str(path))


def _shard_index(template_path: Path, shard_path: Path, x: np.ndarray, ids: np.ndarray):
    import faiss

    if shard_path.exists():
        return faiss.read_index(str(shard_path))
    index = faiss.read_index(str(template_path))
    index.add_with_ids(x, ids)
    shard_path.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(shard_path))
    return index


def _exact_topk(vecs: np.ndarray, ids: np.ndarray, q: np.ndarray, k: int, cache: Path) -> np.ndarray:
    import faiss

    path = cache / f"gt_q{len(q)}_k{k}.npy"
    if path.exists():
        return np.load(path)
    flat = faiss.IndexFlatIP(vecs.shape[1])
    flat.add(np.ascontiguousarray(vecs, dtype=np.float32))
    _, rows = flat.search(q, k)
    gt = ids[rows]
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, gt)
    return gt


def _side_by_side(buf: np.ndarray) -> np.ndarray:
    """(ranks, nq, w) gathered blocks -> (nq, ranks*w) rows for merge_topk_batch."""
    ranks, nq, w = buf.shape
    return buf.transpose(1, 0, 2).reshape(nq, ranks * w)


def main() -> None:
    ap = argparse.ArgumentParser(description="Strong scaling of sharded FAISS retrieval")
    ap.add_argument("--vectors-dir", type=Path, default=Path("indexes/trec_covid/s1/shard_0000"),
                    help="directory holding the unsharded vectors.npy and ids.npy")
    ap.add_argument("--cache", type=Path, default=Path("indexes/trec_covid_scaling"))
    ap.add_argument("--kind", choices=["ivf_flat", "ivf_sq8", "flat"], default="ivf_flat")
    ap.add_argument("--threads", type=int, default=1, help="FAISS OpenMP threads per rank")
    ap.add_argument("--queries", type=int, default=3840)
    ap.add_argument("--batch", type=int, default=120,
                    help="queries per broadcast round; 120 divides evenly over 1-6, 8 and 10 "
                         "threads, so FAISS's static split of a batch across threads is balanced")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--m", type=int, default=None,
                    help="candidates returned per shard (default k: shards rank by the same "
                         "score as the merge, so a shard's (k+1)-th hit can never be global top-k)")
    ap.add_argument("--nlist", type=int, default=4096, help="requested nlist, clamped as for serving")
    ap.add_argument("--nprobe", type=int, default=16)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--out", type=Path, default=Path("results/raw/scaling.jsonl"))
    ap.add_argument("--tag", type=str, default="native",
                    help="topology label stored with each row (e.g. native, docker-1container, "
                         "docker-per-rank-tcp)")
    args = ap.parse_args()

    import faiss
    from mpi4py import MPI

    comm = MPI.COMM_WORLD
    rank, ranks = comm.Get_rank(), comm.Get_size()
    is_ivf = args.kind != "flat"
    m = args.m or args.k
    if args.queries % args.batch:
        raise SystemExit("--queries must be a multiple of --batch")

    ids_all = np.load(args.vectors_dir / "ids.npy")
    vecs_all = np.load(args.vectors_dir / "vectors.npy", mmap_mode="r")
    n_total, d = vecs_all.shape
    nlist = _effective_nlist(args.nlist, n_total)

    # Index preparation is a one-off outside the timed region; give it every core
    # this rank can fairly claim, then drop to the thread count under test.
    faiss.omp_set_num_threads(max(1, (os.cpu_count() or 1) // ranks))
    template = _trained_template(comm, rank, args.kind, vecs_all, nlist, args.cache)
    mask = (ids_all % ranks) == rank
    shard = _shard_index(
        args.cache / f"{args.kind}_nlist{nlist}_trained.index",
        args.cache / f"r{ranks}" / f"shard_{rank:04d}" / f"{args.kind}_nlist{nlist}.index",
        np.ascontiguousarray(vecs_all[mask], dtype=np.float32),
        ids_all[mask].astype(np.int64),
    )

    coarse = None
    nprobe_local = 0
    if is_ivf:
        ivf = faiss.extract_index_ivf(shard)
        ivf.nprobe = args.nprobe
        # parallel_mode 0 parallelises inside search() by slicing queries and leaves
        # search_preassigned() sequential; mode 3 splits queries inside the latter.
        ivf.parallel_mode = 3
        centroids = faiss.downcast_index(template.quantizer).reconstruct_n(0, nlist)
        lo, hi = rank * nlist // ranks, (rank + 1) * nlist // ranks
        coarse = faiss.IndexFlatIP(d)
        coarse.add(centroids[lo:hi])
        nprobe_local = min(args.nprobe, nlist // ranks)
        if nprobe_local < args.nprobe and ranks > 1:
            raise SystemExit("centroid slices smaller than nprobe; use fewer ranks")
    del template

    q_all = gt = None
    if rank == 0:
        rng = np.random.default_rng(args.seed)
        rows = np.sort(rng.choice(n_total, size=args.queries, replace=False))
        q_all = np.ascontiguousarray(vecs_all[rows], dtype=np.float32)
        gt = _exact_topk(vecs_all, ids_all, q_all, args.k, args.cache)

    # Above 20 queries per call FAISS hands distance computation to BLAS, which on
    # macOS is Accelerate running on the shared AMX matrix unit: its parallelism is
    # outside OpenMP's control and would confound the thread sweep. The OpenMP
    # kernels are also faster here (0.094 s vs 0.125 s for 2048 IVF-Flat queries).
    faiss.cvar.distance_compute_blas_threshold = 1 << 30
    faiss.omp_set_num_threads(args.threads)

    nq, k = args.batch, args.k
    n_batches = args.queries // nq
    q_buf = np.empty((nq, d), dtype=np.float32)
    cell_d = np.empty((ranks, nq, nprobe_local), dtype=np.float32)
    cell_i = np.empty((ranks, nq, nprobe_local), dtype=np.int64)
    recv_d = np.empty((ranks, nq, m), dtype=np.float32) if rank == 0 else None
    recv_i = np.empty((ranks, nq, m), dtype=np.int64) if rank == 0 else None
    final_ids = np.empty((args.queries, k), dtype=np.int64) if rank == 0 else None
    phase_names = ("bcast", "coarse", "allgather", "scan", "gather", "merge")

    def one_pass() -> dict[str, float]:
        phase = dict.fromkeys(phase_names, 0.0)
        comm.Barrier()
        t_start = time.perf_counter()
        for b in range(n_batches):
            t0 = time.perf_counter()
            if rank == 0:
                q_buf[:] = q_all[b * nq:(b + 1) * nq]
            comm.Bcast(q_buf, root=0)
            t1 = time.perf_counter()
            if is_ivf:
                dist, cell = coarse.search(q_buf, nprobe_local)
                cell += lo
                t2 = time.perf_counter()
                comm.Allgather(dist, cell_d)
                comm.Allgather(cell, cell_i)
                assign, assign_d = merge_topk_batch(_side_by_side(cell_i), _side_by_side(cell_d),
                                                    args.nprobe)
                t3 = time.perf_counter()
                dist, lab = shard.search_preassigned(q_buf, m, assign, assign_d)
            else:
                t2 = t3 = t1
                dist, lab = shard.search(q_buf, m)
            t4 = time.perf_counter()
            comm.Gather(np.ascontiguousarray(dist), recv_d, root=0)
            comm.Gather(np.ascontiguousarray(lab), recv_i, root=0)
            t5 = time.perf_counter()
            if rank == 0:
                final_ids[b * nq:(b + 1) * nq] = merge_topk_batch(
                    _side_by_side(recv_i), _side_by_side(recv_d), k)[0]
            t6 = time.perf_counter()
            for name, dt in zip(phase_names, (t1 - t0, t2 - t1, t3 - t2, t4 - t3, t5 - t4, t6 - t5),
                                strict=True):
                phase[name] += dt
        phase["wall"] = time.perf_counter() - t_start
        return phase

    one_pass()  # warm-up: page in the inverted lists, spin up the OpenMP pool
    passes = [one_pass() for _ in range(args.reps)]

    # Per-rank compute time exposes load imbalance between shards.
    compute_by_rank = comm.gather(
        statistics.median(p["coarse"] + p["scan"] for p in passes), root=0)
    if rank != 0:
        return

    walls = [p["wall"] for p in passes]
    median_pass = min(passes, key=lambda p: abs(p["wall"] - statistics.median(walls)))
    recall = float(np.mean([
        len(set(gt[i].tolist()) & set(final_ids[i].tolist())) / k for i in range(args.queries)
    ]))
    mode = "sequential" if ranks * args.threads == 1 else (
        "openmp" if ranks == 1 else "mpi" if args.threads == 1 else "hybrid")
    row = {
        "kind": args.kind,
        "topology": args.tag,
        "decomposition": "two_phase_ivf" if is_ivf else "flat_shards",
        "mode": mode,
        "ranks": ranks,
        "threads": args.threads,
        "p": ranks * args.threads,
        "queries": args.queries,
        "batch": nq,
        "k": k,
        "m": m,
        "n_docs": int(n_total),
        "nlist": int(nlist) if is_ivf else None,
        "nprobe": args.nprobe if is_ivf else None,
        "reps": args.reps,
        "wall_s": walls,
        "wall_median_s": statistics.median(walls),
        "phases_median_pass_s": {name: median_pass[name] for name in phase_names},
        "compute_s_by_rank": compute_by_rank,
        "recall_at_k": recall,
        "env": {
            "host": platform.node(),
            "machine": platform.machine(),
            "cpu_count": os.cpu_count(),
            "loadavg_1m_at_end": os.getloadavg()[0],
            "faiss": faiss.__version__,
            "mpi": MPI.Get_library_version().splitlines()[0],
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")
    print(f"[{args.kind}] {mode:10s} r={ranks} t={args.threads} p={row['p']:2d}  "
          f"T={row['wall_median_s']:.3f}s  (min {min(walls):.3f}, max {max(walls):.3f})  "
          f"recall@{k}={recall:.4f}", flush=True)


if __name__ == "__main__":
    main()
