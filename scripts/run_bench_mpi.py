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

  At steady state a batch leaves the pipeline once per slowest-stage time, so the
  pipeline speedup over --schedule sequential is bounded by
  (sum of stage times) / (slowest stage time).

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

Replicated encoders (--encoder-ranks E > 0, pipelined only)
────────────────────────────────────────────────────────────
  World ranks S+1..S+E are CPU encoder replicas (data parallelism over query
  batches). _encoder_owner() assigns each batch statically: a --gpu-share fraction
  stays on the coordinator's GPU thread, the rest is dealt round-robin to the
  replicas, which send (vectors, encode time) point-to-point with tag = batch id.
  Search collectives run on a sub-communicator of the coordinator and shard ranks,
  so the replicas never take part in bcast/gather; the coordinator still issues
  every MPI call from its main thread.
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
import os
import queue
import threading
import time
from pathlib import Path

import numpy as np

from sharded_faiss.distributed.mpi_topology import MpiTopology
from sharded_faiss.embed.encoder import Encoder
from sharded_faiss.index.faiss_factory import build_index, load_index, set_faiss_threads
from sharded_faiss.index.search import batch_search_topk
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


_START_TAG = 32000  # above any batch id used as a tag for encoded vectors


def _encoder_owner(bid: int, gpu_share: float, first_rank: int, replicas: int) -> int | None:
    """World rank that encodes batch bid, or None for the coordinator's GPU.

    GPU batches are spread evenly through the sequence rather than taken as a prefix,
    so the coordinator, which consumes batches in order, waits on neither side.
    """
    if replicas == 0 or int((bid + 1) * gpu_share + 1e-9) > int(bid * gpu_share + 1e-9):
        return None
    cpu_index = bid - int(bid * gpu_share + 1e-9)
    return first_rank + cpu_index % replicas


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


def _report(
    args: argparse.Namespace, mode: str, ps: PipelineStats,
    recalls: list[float], latencies_ms: list[float], device: str,
) -> None:
    lat = np.array(latencies_ms, dtype=np.float64)
    rpt = ps.report()
    print(
        f"{mode} ({args.schedule}) results:",
        f"q={len(recalls)}",
        f"shards={args.shards}",
        f"encoder={device}",
        f"mean_recall@{args.k}={float(np.mean(recalls)):.4f}",
        f"p50_ms={float(np.percentile(lat, 50)):.2f}",
        f"p95_ms={float(np.percentile(lat, 95)):.2f}",
        f"p99_ms={float(np.percentile(lat, 99)):.2f}",
        f"QPS={rpt['qps']:.1f}",
    )
    ps.print_report(prefix=f"{mode}-{args.schedule}")
    if args.json_out is None:
        return
    row = {
        "driver": "run_bench_mpi.py",
        "mode": mode,
        "schedule": args.schedule,
        "shards": args.shards,
        "index_root": str(args.index_root),
        "queries": len(recalls),
        "mpi_batch": args.mpi_batch,
        "k": args.k,
        "m": args.m,
        "use_rerank": args.use_rerank,
        "omp_threads": args.omp_threads,
        "encoder_device": device,
        "encoder_ranks": args.encoder_ranks,
        "gpu_share": args.gpu_share if args.encoder_ranks else 1.0,
        "encode_queue_depth": args.encode_queue_depth,
        "mpi_yield_when_idle": os.environ.get("OMPI_MCA_mpi_yield_when_idle", "0"),
        "mean_recall_at_k": float(np.mean(recalls)),
        "p50_ms": float(np.percentile(lat, 50)),
        "p99_ms": float(np.percentile(lat, 99)),
        **rpt,
    }
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    with args.json_out.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


def _recalls_in_order(gold, k: int, q_vecs_by_batch: dict, final_ids: dict) -> list[float]:
    """Recall against the exact index, computed after the timed window closes."""
    order = sorted(final_ids)
    q = np.concatenate([q_vecs_by_batch[b] for b in sorted(q_vecs_by_batch)])
    _, gold_ids = gold.search(np.ascontiguousarray(q, dtype=np.float32), k)
    return [recall_at_k(gold_ids[i], final_ids[key], k) for i, key in enumerate(order)]


# ─── standalone (no MPI) 4-stage pipeline ─────────────────────────────────────

def _run_standalone(args: argparse.Namespace) -> None:
    """
    4-stage query path in one process, pipelined on threads or run sequentially.

    Stage 1 (Thread-1)  Encoder:  transformer neural-net inference
    Stage 2 (Thread-2)  Searcher: FAISS ANN on every shard (FAISS OpenMP inside)
    Stage 3 (Thread-3)  Merger:   parallel_merge_topk
    Stage 4 (Thread-3)  Reranker: BM25 lexical scoring (same thread as merge)

    --schedule pipelined gives each stage its own thread, so different stages work
    on different micro-batches at the same time (task parallelism). --schedule
    sequential runs the identical stage code one batch at a time on one thread and
    is the baseline the pipeline speedup is measured against.
    """
    import concurrent.futures as cf

    encoder = Encoder(model_name=args.model, device=args.device)
    if args.omp_threads > 0:
        set_faiss_threads(args.omp_threads)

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

    reranker: BM25Index | None = None
    if args.use_rerank:
        reranker = BM25Index.build(all_texts, gold_ids_arr.tolist())

    meta0 = (args.index_root / "shard_0000" / "meta.jsonl").read_text().splitlines()
    rng = np.random.default_rng(args.seed)
    q_lines = rng.choice(meta0, size=min(args.queries, len(meta0)), replace=False)
    query_texts = [json.loads(line)["text"] for line in q_lines]
    batches = list(_batched(query_texts, args.mpi_batch))

    # Loading the model takes seconds and happens once per process. Inside the
    # timed window it would be charged to Stage 1, dominate both the stage sum and
    # the wall time, and pull the measured pipeline speedup towards 1.
    encoder.encode_texts(batches[0], batch_size=len(batches[0]))
    device = encoder.resolved_device

    final_ids: dict[tuple[int, int], np.ndarray] = {}
    q_vecs_by_batch: dict[int, np.ndarray] = {}
    latencies_ms: list[float] = []
    ps = PipelineStats()

    def encode(batch: list[str]) -> tuple[np.ndarray, float]:
        with Timer() as t:
            vecs = encoder.encode_texts(batch, batch_size=len(batch))
        return vecs, t.dt

    def search(vecs: np.ndarray) -> tuple[list, float]:
        t0 = time.perf_counter()
        if args.timeout_s > 0:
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
        return shard_results, time.perf_counter() - t0

    def merge_rerank(bid, texts, vecs, shard_results, t_enc, t_srch) -> None:
        nq = vecs.shape[0]
        for qi in range(nq):
            cand_lists = [
                CandidateList(ids=sr.ids[qi], scores=sr.scores[qi]) for sr in shard_results
            ]
            with Timer() as tm:
                merged = parallel_merge_topk(cand_lists, args.k, args.merge_threads)
            with Timer() as tr:
                if reranker is not None:
                    final = np.array(reranker.rerank(texts[qi], merged.ids.tolist(), args.k),
                                     dtype=np.int64)
                else:
                    final = merged.ids[: args.k]
            final_ids[(bid, qi)] = final
            st = StageTimes(encode_s=t_enc / nq, search_s=t_srch / nq,
                            merge_s=tm.dt, rerank_s=tr.dt)
            ps.add(st)
            latencies_ms.append(st.sequential_sum_s * 1000)
        q_vecs_by_batch[bid] = vecs

    t_wall_start = time.perf_counter()
    if args.schedule == "sequential":
        for bid, batch in enumerate(batches):
            vecs, t_enc = encode(batch)
            shard_results, t_srch = search(vecs)
            merge_rerank(bid, batch, vecs, shard_results, t_enc, t_srch)
    else:
        enc_q: queue.Queue[tuple | None] = queue.Queue(maxsize=args.encode_queue_depth)
        srch_q: queue.Queue[tuple | None] = queue.Queue(maxsize=args.result_queue_depth)

        def stage1_encode() -> None:
            for bid, batch in enumerate(batches):
                vecs, t_enc = encode(batch)
                enc_q.put((bid, batch, vecs, t_enc))
            enc_q.put(None)

        def stage2_search() -> None:
            while (item := enc_q.get()) is not None:
                bid, texts, vecs, t_enc = item
                shard_results, t_srch = search(vecs)
                srch_q.put((bid, texts, vecs, shard_results, t_enc, t_srch))
            srch_q.put(None)

        def stage34_merge_rerank() -> None:
            while (item := srch_q.get()) is not None:
                merge_rerank(*item)

        # TASK PARALLELISM. While Stage 2 searches B_i, Stage 1 encodes B_{i+1} and
        # Stages 3-4 merge and rerank B_{i-1}: three algorithmically different
        # routines on three different batches at once. Torch and FAISS release the
        # GIL inside their kernels, which is what lets these threads overlap.
        threads = [
            threading.Thread(target=stage1_encode, name="Enc", daemon=True),
            threading.Thread(target=stage2_search, name="Srch", daemon=True),
            threading.Thread(target=stage34_merge_rerank, name="Merg", daemon=True),
        ]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
    ps.wall_s = time.perf_counter() - t_wall_start

    recalls = _recalls_in_order(gold, args.k, q_vecs_by_batch, final_ids)
    _report(args, "standalone", ps, recalls, latencies_ms, device)


# ─── MPI coordinator path ──────────────────────────────────────────────────────

def _run_mpi_coordinator(
    comm, topo: MpiTopology, args: argparse.Namespace,
    encoder: Encoder, gold, query_texts: list[str],
    all_texts: list[str], gold_ids: np.ndarray, world=None,
) -> None:
    """
    Coordinator rank: Stage 1 and Stages 3-4 locally, Stage 2 on the shard ranks.

    Pipelined: Thread-1 encodes, the main thread (Thread-2) runs the collectives,
    Thread-3 merges and reranks, so at steady state
      enc(B_{i+1})  ∥  bcast/search/gather(B_i)  ∥  merge+rerank(B_{i-1}).
    Sequential: the same three steps one batch at a time on the main thread.
    """
    reranker: BM25Index | None = None
    if args.use_rerank:
        reranker = BM25Index.build(all_texts, gold_ids.tolist())

    batches = list(_batched(query_texts, args.mpi_batch))
    shard_ranks = list(range(1, topo.shard_count + 1))

    # Shard ranks wait in their first bcast meanwhile; see _run_standalone for why
    # the model load must stay outside the timed window.
    encoder.encode_texts(batches[0], batch_size=len(batches[0]))
    device = encoder.resolved_device
    first_replica = topo.shard_count + 1
    if args.encoder_ranks:
        device = f"{device}+{args.encoder_ranks}cpu"

    def owner(bid: int) -> int | None:
        return _encoder_owner(bid, args.gpu_share, first_replica, args.encoder_ranks)

    final_ids: dict[tuple[int, int], np.ndarray] = {}
    q_vecs_by_batch: dict[int, np.ndarray] = {}
    latencies_ms: list[float] = []
    ps = PipelineStats()

    def encode(batch: list[str]) -> tuple[np.ndarray, float]:
        with Timer() as t:
            vecs = encoder.encode_texts(batch, batch_size=len(batch))
        return vecs, t.dt

    def round_trip(q_vecs: np.ndarray, batch_id: int):
        nq = q_vecs.shape[0]
        t_fanout0 = time.perf_counter()
        comm.bcast(nq, root=topo.coordinator_rank)
        comm.bcast(q_vecs, root=topo.coordinator_rank)
        t_fanout = time.perf_counter() - t_fanout0

        t_gather0 = time.perf_counter()
        if args.timeout_s > 0:
            raw = _gather_with_timeout(comm, shard_ranks, batch_id % 997, args.timeout_s)
            gathered_list = [raw.get(r) for r in shard_ranks]
        else:
            gathered_list = comm.gather(None, root=topo.coordinator_rank)[1:]
        t_gather = time.perf_counter() - t_gather0

        # gathered_list[shard] holds one CandidateList per query; regroup by query,
        # skipping shards the straggler timeout dropped.
        per_query = [
            [res[qi] for res in gathered_list if res is not None and qi < len(res)]
            for qi in range(nq)
        ]
        return per_query, t_fanout, t_gather

    def merge_rerank(bid, texts, q_vecs, per_query, t_enc, t_fanout, t_gather) -> None:
        nq = len(texts)
        for qi, (q_text, cand_lists) in enumerate(zip(texts, per_query, strict=True)):
            with Timer() as tm:
                merged = parallel_merge_topk(cand_lists, args.k, args.merge_threads)
            with Timer() as tr:
                if reranker is not None:
                    final = np.array(reranker.rerank(q_text, merged.ids.tolist(), args.k),
                                     dtype=np.int64)
                else:
                    final = merged.ids[: args.k]
            final_ids[(bid, qi)] = final
            # Broadcast and gather are per-batch collectives; amortising them over
            # the batch keeps every StageTimes per-query and the stages summable.
            st = StageTimes(encode_s=t_enc / nq, fanout_s=t_fanout / nq,
                            gather_s=t_gather / nq, merge_s=tm.dt, rerank_s=tr.dt)
            ps.add(st)
            latencies_ms.append(st.sequential_sum_s * 1000)
        q_vecs_by_batch[bid] = q_vecs

    t_wall_start = time.perf_counter()
    for r in range(first_replica, first_replica + args.encoder_ranks):
        world.send(None, dest=r, tag=_START_TAG)
    if args.schedule == "sequential":
        for bid, batch in enumerate(batches):
            q_vecs, t_enc = encode(batch)
            per_query, t_fanout, t_gather = round_trip(q_vecs, bid)
            merge_rerank(bid, batch, q_vecs, per_query, t_enc, t_fanout, t_gather)
    else:
        enc_q: queue.Queue[tuple | None] = queue.Queue(maxsize=args.encode_queue_depth)
        res_q: queue.Queue[tuple | None] = queue.Queue(maxsize=args.result_queue_depth)

        def encoder_worker() -> None:
            for bid, batch in enumerate(batches):
                if owner(bid) is None:
                    q_vecs, t_enc = encode(batch)
                    enc_q.put((bid, batch, q_vecs, t_enc))

        def merger_worker() -> None:
            while (item := res_q.get()) is not None:
                merge_rerank(*item)

        # TASK PARALLELISM (MPI mode). Same decomposition as standalone, but Stage 2
        # runs on the shard ranks: while this thread is inside the collectives for
        # B_i, the encoder works on B_{i+1} and the merger on B_{i-1}.
        enc_thread = threading.Thread(target=encoder_worker, name="Enc", daemon=True)
        merg_thread = threading.Thread(target=merger_worker, name="Merg", daemon=True)
        enc_thread.start()
        merg_thread.start()
        for bid, batch in enumerate(batches):
            if (src := owner(bid)) is None:
                _, _, q_vecs, t_enc = enc_q.get()
            else:
                q_vecs, t_enc = world.recv(source=src, tag=bid)
            per_query, t_fanout, t_gather = round_trip(q_vecs, bid)
            res_q.put((bid, batch, q_vecs, per_query, t_enc, t_fanout, t_gather))
        res_q.put(None)
        enc_thread.join()
        merg_thread.join()
    ps.wall_s = time.perf_counter() - t_wall_start

    # nq = 0 tells the shard ranks to leave their loop; they answer with one
    # final gather so every rank issues the same collective sequence.
    comm.bcast(0, root=topo.coordinator_rank)
    comm.gather(None, root=topo.coordinator_rank)

    recalls = _recalls_in_order(gold, args.k, q_vecs_by_batch, final_ids)
    _report(args, "mpi", ps, recalls, latencies_ms, device)


# ─── MPI encoder replica path ──────────────────────────────────────────────────

def _run_mpi_encoder(world, args: argparse.Namespace) -> None:
    """CPU encoder replica: encode the batches _encoder_owner() assigns to this rank
    and stream them to the coordinator once its timed window opens."""
    import torch

    torch.set_num_threads(1)
    rank = world.Get_rank()
    texts = _load_query_texts(args.index_root, args.index_root / "shard_0000",
                              args.queries, args.seed)
    batches = list(_batched(texts, args.mpi_batch))
    mine = [b for b in range(len(batches))
            if _encoder_owner(b, args.gpu_share, args.shards + 1, args.encoder_ranks) == rank]
    encoder = Encoder(model_name=args.model, device="cpu")
    encoder.encode_texts(batches[0], batch_size=len(batches[0]))  # warm-up: model load
    world.recv(source=0, tag=_START_TAG)
    reqs = []
    for bid in mine:
        with Timer() as t:
            vecs = encoder.encode_texts(batches[bid], batch_size=len(batches[bid]))
        reqs.append(world.isend((vecs, t.dt), dest=0, tag=bid))
    for req in reqs:
        req.wait()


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
    ap.add_argument("--schedule", choices=["pipelined", "sequential"], default="pipelined",
                    help="pipelined: one thread per stage (task parallelism); sequential: "
                         "same stages one batch at a time, the baseline for pipeline speedup")
    ap.add_argument("--device", type=str, default=None,
                    help="encoder device (cpu, mps, cuda); default lets sentence-transformers "
                         "choose, which is the Apple GPU (mps) on the reference machine")
    ap.add_argument("--encoder-ranks", type=int, default=0,
                    help="extra ranks after the shard ranks that encode on the CPU "
                         "(pipelined schedule only)")
    ap.add_argument("--gpu-share", type=float, default=0.5,
                    help="with --encoder-ranks, fraction of batches the coordinator encodes")
    ap.add_argument("--json-out", type=Path, default=None,
                    help="append one JSON result row to this file")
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

    world = comm
    if args.encoder_ranks:
        if args.schedule != "pipelined":
            raise SystemExit("--encoder-ranks requires --schedule pipelined")
        is_replica = world_rank > args.shards
        comm = world.Split(1 if is_replica else 0, world_rank)
        if is_replica:
            _run_mpi_encoder(world, args)
            return
    topo = MpiTopology(world_size=comm.Get_size(), world_rank=comm.Get_rank(),
                       shard_count=args.shards)
    topo.validate()

    encoder = Encoder(model_name=args.model, device=args.device)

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
            comm, topo, args, encoder, gold, query_texts, all_texts, gold_ids, world
        )
    else:
        _run_mpi_shard(comm, topo, args, shard_index)


if __name__ == "__main__":
    main()
