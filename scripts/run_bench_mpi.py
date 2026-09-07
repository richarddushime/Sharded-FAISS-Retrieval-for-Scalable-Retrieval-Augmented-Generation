"""
run_bench_mpi.py — 4-stage task-parallel pipeline over MPI shard topology.

Parallelism axes demonstrated
──────────────────────────────
  Data (inter-node MPI):
      S MPI shard ranks each run IDENTICAL FAISS ANN search on DISJOINT corpus
      partitions.  Same algorithm, different data → data parallelism.

  Task (intra-node threads):
      Coordinator runs a 3-thread pipeline where each thread executes a
      DIFFERENT algorithm concurrently on DIFFERENT query batches:
        Thread-1 Encoder   — transformer neural-net inference (sentence-transformers)
        Thread-2 MPI main  — MPI bcast/gather collectives (network I/O)
        Thread-3 Merger    — heap sort (parallel_merge_topk) + BM25 lexical scoring
      These three are algorithmically unrelated operations.  Running them
      concurrently on successive query micro-batches is task parallelism.

  Intra-node OpenMP (shard ranks):
      Each shard rank calls FAISS batch_search_topk() which passes a (nq, d)
      query matrix to FAISS; FAISS uses its internal OpenMP thread pool to
      search all nq queries in parallel within the shard.

Pipeline timeline (steady state)
─────────────────────────────────
  Batch:         B0           B1           B2
  Enc-Thread:  [enc B0]    [enc B1]    [enc B2]
  MPI-Thread:          [bcast0][gath0][bcast1][gath1][bcast2]
  Merge-Thread:                      [merge+rerank B0][merge+rerank B1]
  Shard ranks:               [srch B0]           [srch B1]

  overlap savings ≈ enc_time + merge_time per batch (at steady state)

MPI protocol (batch mode)
──────────────────────────
  Coordinator → all ranks: bcast(int nq)         — query count; 0 = stop
  if nq > 0:
    Coordinator → all ranks: bcast(float32 q_vecs[nq, d])
    Shard ranks: batch_search_topk → gather(results) back to coordinator
    Coordinator: receives gathered results, pushes to merge thread
  if nq == 0:
    All ranks: gather(None) to drain, then break

Straggler timeout (--timeout-s > 0)
─────────────────────────────────────
  Uses MPI point-to-point isend/irecv so shard sends are non-blocking.
  Coordinator polls with Request.test() until deadline, then cancels
  remaining requests (stragglers get None → excluded from merge).
  This path deliberately avoids comm.gather() entirely on both sides —
  gather() is a blocking collective that needs every rank (including
  root) to call it in lockstep, and the coordinator only wants to wait
  up to the deadline, not indefinitely. Mixing point-to-point recv on
  the coordinator with a collective gather() on the shards would
  deadlock every shard rank on the first batch.
  Note: correct for shared-memory MPI (Docker/K8s same-node); for real
  WAN deployments a proper ACK handshake is needed.
"""
from __future__ import annotations

import argparse
import json
import queue
import threading
import time
from pathlib import Path

import numpy as np

from sharded_faiss.distributed.mpi_topology import MpiTopology
from sharded_faiss.embed.encoder import Encoder
from sharded_faiss.index.faiss_factory import build_index, load_index, set_faiss_threads
from sharded_faiss.index.search import batch_search_topk, search_topk
from sharded_faiss.merge.topk import CandidateList, parallel_merge_topk
from sharded_faiss.observability.metrics import PipelineStats, StageTimes, Timer
from sharded_faiss.rerank.bm25 import BM25Index
from sharded_faiss.shard.storage import ShardStore

# ─── helpers ──────────────────────────────────────────────────────────────────

def recall_at_k(gold: np.ndarray, got: np.ndarray, k: int) -> float:
    g = set(map(int, gold[:k]))
    if not g:
        return 0.0
    return len(g.intersection(set(map(int, got[:k])))) / float(k)


def _load_query_texts(index_root: Path, shard_0_dir: Path, n: int, seed: int) -> list[str]:
    meta0 = (shard_0_dir / "meta.jsonl").read_text(encoding="utf-8").splitlines()
    rng = np.random.default_rng(seed)
    chosen = rng.choice(meta0, size=min(n, len(meta0)), replace=False)
    return [json.loads(line)["text"] for line in chosen]


def _batched(lst: list, size: int):
    for i in range(0, len(lst), size):
        yield lst[i : i + size]


# ─── straggler-aware gather (MPI point-to-point, non-blocking) ────────────────

def _gather_with_timeout(comm, shard_ranks: list[int], tag: int, timeout_s: float):
    """
    Non-blocking gather: start irecv for each shard, poll with .test() until
    deadline, cancel stragglers.  Shard ranks must use isend (non-blocking).
    Returns dict {rank: result | None}.
    """
    reqs = {rank: comm.irecv(source=rank, tag=tag) for rank in shard_ranks}
    results: dict[int, object] = {}
    deadline = time.perf_counter() + timeout_s

    while reqs and time.perf_counter() < deadline:
        done_ranks = []
        for rank, req in reqs.items():
            completed, data = req.test()
            if completed:
                results[rank] = data
                done_ranks.append(rank)
        for r in done_ranks:
            del reqs[r]
        if reqs:
            time.sleep(1e-5)  # 10 µs spin

    for rank, req in reqs.items():
        req.cancel()
        results[rank] = None  # straggler excluded from merge

    return results


# ─── standalone (no MPI) 4-stage pipeline ─────────────────────────────────────

def _run_standalone(args: argparse.Namespace) -> None:
    """
    4-stage task-parallel pipeline using Python threads.

    Stage 1 (Thread-1)  Encoder:  transformer neural-net inference
    Stage 2 (Thread-2)  Searcher: multi-shard FAISS ANN via ThreadPoolExecutor
    Stage 3 (Thread-3)  Merger:   parallel_merge_topk (heap sort, n_threads)
    Stage 4 (Thread-3)  Reranker: BM25 lexical scoring (same thread as merge,
                                  overlaps with Stage 2 of the NEXT batch)

    Each stage processes a DIFFERENT query batch concurrently → task parallelism.
    """
    import concurrent.futures as cf

    encoder = Encoder(model_name=args.model)
    if args.omp_threads > 0:
        set_faiss_threads(args.omp_threads)

    # Load shard indexes
    shard_indexes, all_ids, all_vecs, all_texts = [], [], [], []
    for sid in range(args.shards):
        shard_dir = args.index_root / f"shard_{sid:04d}"
        shard_indexes.append(load_index(shard_dir / "faiss.index"))
        store = ShardStore(shard_dir=shard_dir)
        ids, vecs = store.load_ids_vectors()
        all_ids.append(ids)
        all_vecs.append(vecs)
        texts = [json.loads(line)["text"] for line in (shard_dir / "meta.jsonl").read_text().splitlines()]
        all_texts.extend(texts)

    gold_ids_arr = np.concatenate(all_ids).astype(np.int64)
    gold_vecs_arr = np.concatenate(all_vecs).astype(np.float32)
    gold_cfg = __import__("sharded_faiss.config").config.IndexConfig(
        kind="flat", dim=int(gold_vecs_arr.shape[1]), metric="ip"
    )
    gold = build_index(gold_cfg, gold_vecs_arr, ids=gold_ids_arr)

    # Build BM25 index (Stage 4) over full corpus text
    reranker: BM25Index | None = None
    if args.use_rerank:
        reranker = BM25Index.build(all_texts, gold_ids_arr.tolist())

    # Sample query texts
    meta0 = (args.index_root / "shard_0000" / "meta.jsonl").read_text().splitlines()
    rng = np.random.default_rng(args.seed)
    q_lines = rng.choice(meta0, size=min(args.queries, len(meta0)), replace=False)
    query_texts = [json.loads(line)["text"] for line in q_lines]
    batches = list(_batched(query_texts, args.mpi_batch))

    # Queues connecting pipeline stages (bounded to limit memory)
    enc_q: queue.Queue[tuple | None] = queue.Queue(maxsize=3)
    srch_q: queue.Queue[tuple | None] = queue.Queue(maxsize=3)
    merg_q: queue.Queue[tuple | None] = queue.Queue(maxsize=3)

    recalls: list[float] = []
    latencies: list[float] = []
    ps = PipelineStats()
    eval_overhead_s = 0.0  # exact gold-index search for recall@k; not part of the
                            # production pipeline, so it must not count against
                            # wall_s when computing overlap_savings/pipeline_speedup

    # ── Stage 1: Encoder thread ────────────────────────────────────────────────
    def stage1_encode() -> None:
        for bid, batch in enumerate(batches):
            with Timer() as t:
                vecs = encoder.encode_texts(batch, batch_size=len(batch))
            enc_q.put((bid, batch, vecs, t.dt))
        enc_q.put(None)

    # ── Stage 2: Searcher thread (FAISS ANN on each shard) ────────────────────
    def stage2_search() -> None:
        while True:
            item = enc_q.get()
            if item is None:
                srch_q.put(None)
                return
            bid, texts, vecs, t_enc = item
            t0 = time.perf_counter()
            if args.timeout_s > 0:
                # Parallel shard search with per-shard timeout
                futs = {}
                with cf.ThreadPoolExecutor(max_workers=len(shard_indexes)) as ex:
                    for si, sidx in enumerate(shard_indexes):
                        futs[si] = ex.submit(batch_search_topk, sidx, vecs, args.m)
                    done, _pending = cf.wait(futs.values(), timeout=args.timeout_s)
                    shard_results = []
                    for fut in futs.values():
                        if fut in done:
                            shard_results.append(fut.result())
                        else:
                            fut.cancel()
            else:
                shard_results = [batch_search_topk(sidx, vecs, args.m) for sidx in shard_indexes]
            t_srch = time.perf_counter() - t0
            srch_q.put((bid, texts, vecs, shard_results, t_enc, t_srch))

    # ── Stage 3+4: Merger + Reranker thread ───────────────────────────────────
    def stage3_merge_rerank() -> None:
        nonlocal eval_overhead_s
        while True:
            item = srch_q.get()
            if item is None:
                merg_q.put(None)
                return
            bid, texts, vecs, shard_results, t_enc, t_srch = item
            nq = vecs.shape[0]
            for qi in range(nq):
                qv = vecs[qi]
                cand_lists = [
                    CandidateList(ids=sr.ids[qi], scores=sr.scores[qi])
                    for sr in shard_results
                ]
                with Timer() as tm:
                    merged = parallel_merge_topk(cand_lists, args.k, args.merge_threads)
                with Timer() as tr:
                    if reranker is not None:
                        final_ids = reranker.rerank(texts[qi], merged.ids.tolist(), args.k)
                        final_ids_arr = np.array(final_ids, dtype=np.int64)
                    else:
                        final_ids_arr = merged.ids[: args.k]
                with Timer() as tev:
                    gold_docids = search_topk(gold, qv, args.k).ids
                    rec = recall_at_k(gold_docids, final_ids_arr, args.k)
                eval_overhead_s += tev.dt
                st = StageTimes(
                    encode_s=t_enc / nq,
                    search_s=t_srch / nq,
                    merge_s=tm.dt,
                    rerank_s=tr.dt,
                )
                merg_q.put((rec, st))

    # TASK PARALLELISM (standalone mode). The three threads below run concurrently on
    # *different* query micro-batches: while Stage 2 searches B_i, Stage 1 encodes B_{i+1}
    # and Stage 3 merges/reranks B_{i-1}. The stages are algorithmically unrelated
    # (transformer inference / IVF traversal / heap selection / TF-IDF scoring), which is
    # what distinguishes this from data parallelism. Positive PipelineStats.overlap_savings
    # is the measured evidence that they actually overlapped.
    t_wall_start = time.perf_counter()
    th1 = threading.Thread(target=stage1_encode, name="Enc", daemon=True)
    th2 = threading.Thread(target=stage2_search, name="Srch", daemon=True)
    th3 = threading.Thread(target=stage3_merge_rerank, name="Merg", daemon=True)
    th1.start()
    th2.start()
    th3.start()

    while True:
        item = merg_q.get()
        if item is None:
            break
        rec, st = item
        recalls.append(rec)
        latencies.append(st.encode_s + st.search_s + st.merge_s + st.rerank_s)
        ps.add(st)

    th1.join()
    th2.join()
    th3.join()
    raw_wall_s = time.perf_counter() - t_wall_start
    ps.wall_s = max(0.0, raw_wall_s - eval_overhead_s)

    lat = np.array(latencies, dtype=np.float64) * 1000
    print(
        "Sharded-pipeline (standalone) results:",
        f"q={len(recalls)}",
        f"shards={args.shards}",
        f"mean_recall@{args.k}={float(np.mean(recalls)):.4f}",
        f"p50_ms={float(np.percentile(lat, 50)):.2f}",
        f"p95_ms={float(np.percentile(lat, 95)):.2f}",
        f"p99_ms={float(np.percentile(lat, 99)):.2f}",
        f"QPS={len(recalls)/ps.wall_s:.1f}",
        f"eval_overhead_ms={eval_overhead_s*1000:.1f}",
    )
    ps.print_report(prefix="standalone-pipeline")


# ─── MPI coordinator path ──────────────────────────────────────────────────────

def _run_mpi_coordinator(
    comm, topo: MpiTopology, args: argparse.Namespace,
    encoder: Encoder, gold, query_texts: list[str],
    all_texts: list[str], gold_ids: np.ndarray,
) -> None:
    """
    3-thread pipeline on coordinator rank.

    Thread-1 (Encoder): pre-encodes batches, pushes to enc_q.
    Thread-2 (MPI main — this thread): bcast/gather MPI collectives.
    Thread-3 (Merger): heap-merge + BM25 rerank, computes recall, records stats.

    Overlap at steady state:
      enc(B_{i+1})   ∥  gather(B_i)      — encode overlaps with shard search
      merge(B_i)     ∥  gather(B_{i+1})  — merge overlaps with next shard search
    """
    reranker: BM25Index | None = None
    if args.use_rerank:
        reranker = BM25Index.build(all_texts, gold_ids.tolist())

    batches = list(_batched(query_texts, args.mpi_batch))
    shard_ranks = list(range(1, topo.shard_count + 1))

    enc_q: queue.Queue[tuple | None] = queue.Queue(maxsize=args.encode_queue_depth)
    res_q: queue.Queue[tuple | None] = queue.Queue(maxsize=args.result_queue_depth)

    recalls: list[float] = []
    latencies: list[float] = []
    ps = PipelineStats()
    eval_overhead_s = 0.0  # exact gold-index search for recall@k; not part of the
                            # production pipeline, so it must not count against
                            # wall_s when computing overlap_savings/pipeline_speedup

    # ── Thread-1: Encoder ──────────────────────────────────────────────────────
    def encoder_worker() -> None:
        for bid, batch in enumerate(batches):
            with Timer() as t:
                vecs = encoder.encode_texts(batch, batch_size=len(batch))
            enc_q.put((bid, batch, vecs, t.dt))
        enc_q.put(None)

    # ── Thread-3: Merger + Reranker ────────────────────────────────────────────
    def merger_worker() -> None:
        nonlocal eval_overhead_s
        while True:
            item = res_q.get()
            if item is None:
                return
            bid, texts, q_vecs, shard_cands_per_query, t_enc, t_fanout, t_gather = item
            for q_text, qv, cand_lists in zip(
                texts, q_vecs, shard_cands_per_query, strict=True
            ):
                with Timer() as tm:
                    merged = parallel_merge_topk(cand_lists, args.k, args.merge_threads)
                with Timer() as tr:
                    if reranker is not None:
                        final_ids = reranker.rerank(q_text, merged.ids.tolist(), args.k)
                        final_ids_arr = np.array(final_ids, dtype=np.int64)
                    else:
                        final_ids_arr = merged.ids[: args.k]
                with Timer() as tev:
                    gold_docids = search_topk(gold, qv, args.k).ids
                    rec = recall_at_k(gold_docids, final_ids_arr, args.k)
                eval_overhead_s += tev.dt
                recalls.append(rec)
                nq = len(texts)
                st = StageTimes(
                    encode_s=t_enc / nq,
                    # Broadcast and gather are per-batch collectives; amortise
                    # both over the batch so a StageTimes is per-query and the
                    # stages remain summable. Omitting fanout_s understates
                    # sequential_sum_s, and with it overlap_savings.
                    fanout_s=t_fanout / nq,
                    gather_s=t_gather / nq,
                    merge_s=tm.dt,
                    rerank_s=tr.dt,
                )
                latencies.append(st.sequential_sum_s * 1000)
                ps.add(st)

    # TASK PARALLELISM (MPI mode). Same decomposition as the standalone path, but Stage 2
    # runs on the shard ranks rather than a local thread: this thread pair overlaps encode
    # (B_{i+1}) and merge+rerank (B_{i-1}) with the collectives carrying B_i to and from
    # the shards, so the coordinator is never idle waiting on the network.
    enc_thread = threading.Thread(target=encoder_worker, name="Enc", daemon=True)
    merg_thread = threading.Thread(target=merger_worker, name="Merg", daemon=True)
    enc_thread.start()
    merg_thread.start()

    t_wall_start = time.perf_counter()
    batch_id = 0

    # ── Thread-2 (main): MPI collectives ───────────────────────────────────────
    while True:
        item = enc_q.get()

        if item is None:
            # Signal shards: nq=0 → terminate
            comm.bcast(0, root=topo.coordinator_rank)
            comm.gather(None, root=topo.coordinator_rank)  # drain final gather
            break

        bid, batch_texts, q_vecs, t_enc = item
        nq = q_vecs.shape[0]

        # Fan-out (bcast)
        t_fanout0 = time.perf_counter()
        comm.bcast(nq, root=topo.coordinator_rank)
        comm.bcast(q_vecs, root=topo.coordinator_rank)
        t_fanout = time.perf_counter() - t_fanout0

        # Gather (encoder thread overlaps here for next batch)
        t_gather0 = time.perf_counter()
        if args.timeout_s > 0:
            # Non-blocking gather with straggler cutoff
            # Shards use isend (tag = batch_id % 997)
            tag = batch_id % 997
            raw = _gather_with_timeout(comm, shard_ranks, tag, args.timeout_s)
            gathered_list = [raw.get(r) for r in shard_ranks]
        else:
            gathered = comm.gather(None, root=topo.coordinator_rank)
            gathered_list = gathered[1:]  # index 0 is coordinator's None
        t_gather = time.perf_counter() - t_gather0

        # Organise by query: gathered_list[shard_id] = list[CandidateList] (one per query)
        shard_cands_per_query: list[list[CandidateList]] = []
        for qi in range(nq):
            per_shard = []
            for shard_result in gathered_list:
                if shard_result is None:
                    continue
                if qi < len(shard_result):
                    per_shard.append(shard_result[qi])
            shard_cands_per_query.append(per_shard)

        # Push to merger (non-blocking; merger runs concurrently with next gather)
        res_q.put((bid, batch_texts, q_vecs, shard_cands_per_query, t_enc, t_fanout, t_gather))
        batch_id += 1

    res_q.put(None)
    enc_thread.join()
    merg_thread.join()
    raw_wall_s = time.perf_counter() - t_wall_start
    ps.wall_s = max(0.0, raw_wall_s - eval_overhead_s)

    lat = np.array(latencies, dtype=np.float64)
    print(
        "MPI-pipeline (coordinator) results:",
        f"q={len(recalls)}",
        f"shards={topo.shard_count}",
        f"mean_recall@{args.k}={float(np.mean(recalls)):.4f}",
        f"p50_ms={float(np.percentile(lat, 50)):.2f}",
        f"p95_ms={float(np.percentile(lat, 95)):.2f}",
        f"p99_ms={float(np.percentile(lat, 99)):.2f}",
        f"QPS={len(recalls)/ps.wall_s:.1f}",
        f"eval_overhead_ms={eval_overhead_s*1000:.1f}",
    )
    ps.print_report(prefix="mpi-pipeline")


# ─── MPI shard path ────────────────────────────────────────────────────────────

def _run_mpi_shard(
    comm, topo: MpiTopology, args: argparse.Namespace, shard_index
) -> None:
    """
    Shard rank event loop: receive batched query vectors, search with FAISS
    (OpenMP intra-rank), send results back to coordinator.

    FAISS batch_search_topk() passes a (nq, d) matrix to FAISS which uses its
    internal OpenMP thread pool → intra-node thread parallelism on each shard.

    When timeout_s > 0: use non-blocking isend so coordinator can apply cutoff.
    """
    if args.omp_threads > 0:
        set_faiss_threads(args.omp_threads)

    batch_id = 0
    while True:
        nq = comm.bcast(None, root=topo.coordinator_rank)
        if nq == 0:
            comm.gather(None, root=topo.coordinator_rank)
            break

        q_vecs: np.ndarray = comm.bcast(None, root=topo.coordinator_rank)
        q_vecs = np.asarray(q_vecs, dtype=np.float32)

        # Batch FAISS ANN search — uses FAISS OpenMP internally
        br = batch_search_topk(shard_index, q_vecs, args.m)
        batch_results = [
            CandidateList(ids=br.ids[qi], scores=br.scores[qi])
            for qi in range(br.nq)
        ]

        if args.timeout_s > 0:
            # Point-to-point only: the coordinator drains this round with
            # _gather_with_timeout() (irecv/.test()/.cancel()), NOT comm.gather().
            # comm.gather() is a blocking collective that requires every rank
            # (including root) to call it in lockstep; calling it here while the
            # coordinator only does point-to-point recvs would deadlock every
            # shard rank on the very first batch.
            tag = batch_id % 997
            req = comm.isend(batch_results, dest=topo.coordinator_rank, tag=tag)
            req.wait()  # non-blocking send: completes once buffered in MPI layer
        else:
            comm.gather(batch_results, root=topo.coordinator_rank)

        batch_id += 1


# ─── entry point ──────────────────────────────────────────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser(
        description="4-stage task-parallel FAISS retrieval pipeline (MPI + threads)"
    )
    ap.add_argument("--index-root", type=Path, required=True)
    ap.add_argument("--shards", type=int, required=True)
    ap.add_argument("--model", type=str, default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--dim", type=int, default=384)
    ap.add_argument("--batch-size", type=int, default=64, help="Encoder batch size")
    ap.add_argument("--mpi-batch", type=int, default=16, help="Queries per MPI round")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--m", type=int, default=50)
    ap.add_argument("--queries", type=int, default=200)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--timeout-s", type=float, default=0.0,
                    help="Straggler cutoff (0 = wait-all)")
    ap.add_argument("--omp-threads", type=int, default=0,
                    help="FAISS OpenMP threads per rank (0 = FAISS default)")
    ap.add_argument("--merge-threads", type=int, default=4,
                    help="Threads for parallel_merge_topk on coordinator")
    ap.add_argument("--use-rerank", action="store_true", default=True,
                    help="Enable BM25 Stage-4 reranking")
    ap.add_argument("--no-rerank", dest="use_rerank", action="store_false")
    ap.add_argument("--encode-queue-depth", type=int, default=3)
    ap.add_argument("--result-queue-depth", type=int, default=3)
    args = ap.parse_args()

    # ── MPI init ──────────────────────────────────────────────────────────────
    try:
        from mpi4py import MPI
        comm = MPI.COMM_WORLD
        world_size = comm.Get_size()
        world_rank = comm.Get_rank()
    except Exception:
        comm = None
        world_size = 1
        world_rank = 0

    if world_size == 1:
        _run_standalone(args)
        return

    if comm is None:
        raise SystemExit("mpi4py unavailable; run as plain script for standalone mode.")

    topo = MpiTopology(world_size=world_size, world_rank=world_rank, shard_count=args.shards)
    topo.validate()

    encoder = Encoder(model_name=args.model)

    # ── Shard rank: load local index ──────────────────────────────────────────
    shard_index = None
    if topo.is_shard_rank:
        shard_dir = args.index_root / f"shard_{topo.shard_id:04d}"
        shard_index = load_index(shard_dir / "faiss.index")

    # ── Coordinator: build gold index + collect corpus texts for BM25 ─────────
    gold = None
    query_texts: list[str] = []
    all_texts: list[str] = []
    gold_ids = np.array([], dtype=np.int64)

    if topo.is_coordinator:
        all_ids_l, all_vecs_l = [], []
        for sid in range(args.shards):
            shard_dir = args.index_root / f"shard_{sid:04d}"
            store = ShardStore(shard_dir=shard_dir)
            ids, vecs = store.load_ids_vectors()
            all_ids_l.append(ids)
            all_vecs_l.append(vecs)
            texts = [
                json.loads(line)["text"]
                for line in (shard_dir / "meta.jsonl").read_text().splitlines()
            ]
            all_texts.extend(texts)

        gold_ids = np.concatenate(all_ids_l).astype(np.int64)
        gold_vecs = np.concatenate(all_vecs_l).astype(np.float32)
        gold_cfg = __import__("sharded_faiss.config").config.IndexConfig(
            kind="flat", dim=int(gold_vecs.shape[1]), metric="ip"
        )
        gold = build_index(gold_cfg, gold_vecs, ids=gold_ids)

        query_texts = _load_query_texts(
            args.index_root,
            args.index_root / "shard_0000",
            args.queries,
            args.seed,
        )

    # ── Dispatch ──────────────────────────────────────────────────────────────
    if topo.is_coordinator:
        _run_mpi_coordinator(
            comm, topo, args, encoder, gold, query_texts, all_texts, gold_ids
        )
    else:
        _run_mpi_shard(comm, topo, args, shard_index)


if __name__ == "__main__":
    main()
