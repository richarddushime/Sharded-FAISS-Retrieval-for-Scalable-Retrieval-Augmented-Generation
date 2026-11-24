"""
run_bench_mpi.py — the serving path: a four-stage query pipeline over MPI shard ranks.

    python scripts/run_bench_mpi.py --index-root indexes/scifact/s4 --shards 4
    mpirun -np 5 python scripts/run_bench_mpi.py --index-root indexes/scifact/s4 --shards 4

Without mpirun the whole query path runs in one process (_run_standalone). Under MPI,
rank 0 encodes, merges and reranks, and ranks 1..S each search one shard.

  Data parallelism: the S shard ranks run the same FAISS search on disjoint
      partitions, and inside each rank FAISS's OpenMP pool splits the nq queries of a
      micro-batch.
  Task parallelism: with --schedule pipelined the coordinator runs three threads on
      different micro-batches (Thread-1 encodes, the main thread runs the collectives,
      Thread-3 merges and reranks). --schedule sequential runs the same stage code one
      batch at a time and is the baseline for the pipeline speedup.

Pipeline timeline (steady state)
  Batch:         B0           B1           B2
  Enc-Thread:  [enc B0]    [enc B1]    [enc B2]
  MPI-Thread:          [bcast0][gath0][bcast1][gath1][bcast2]
  Merge-Thread:                      [merge+rerank B0][merge+rerank B1]
  Shard ranks:               [srch B0]           [srch B1]

  A batch leaves the pipeline once per slowest-stage time, so the speedup over
  --schedule sequential is bounded by (sum of stage times) / (slowest stage time).

MPI protocol per micro-batch
  rank 0 -> all: bcast(int nq), where 0 means stop
  nq > 0:   bcast(float32 q_vecs[nq, d]); the shards search and gather() their
            candidate lists to rank 0
  nq == 0:  every rank calls gather(None) once more, so all ranks issue the same
            collective sequence, and the shard loops end

Straggler timeout (--timeout-s > 0)
  Shards send (batch id, candidate lists) on one fixed tag; the coordinator polls
  each shard with a matched probe until the deadline, so a late shard's candidates
  are missing from that batch's merge. The late reply is still received in a later
  batch, recognised by its batch id and dropped, and replies still owed at the end
  are drained before the stop signal: a shard blocked in its send would otherwise
  never reach the final gather. Both sides must stay point-to-point: a shard-side
  gather() would have no matching collective on rank 0, which MPI leaves undefined
  (it can complete under eager buffering on one host and deadlock elsewhere). A
  shard that never replies (a crashed process) still blocks the final drain;
  surviving one would need MPI fault tolerance.

Replicated encoders (--encoder-ranks E > 0, pipelined only)
  World ranks S+1..S+E encode on the CPU. _encoder_owner() assigns each batch
  statically, a --gpu-share fraction to the coordinator's GPU thread and the rest
  round-robin to the replicas, which send (vectors, encode time) point-to-point with
  tag = batch id. Search collectives run on a sub-communicator of the coordinator and
  shard ranks, and the coordinator still issues every MPI call from its main thread.
  The encode queue must then hold more than a few batches (--encode-queue-depth), or
  the GPU thread stalls behind a slower CPU-encoded batch.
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

from sharded_faiss.config import IndexConfig
from sharded_faiss.distributed.mpi_topology import MpiTopology
from sharded_faiss.embed.encoder import Encoder
from sharded_faiss.index.faiss_factory import build_index, load_index, set_faiss_threads
from sharded_faiss.index.search import batch_search_topk
from sharded_faiss.merge.topk import CandidateList, parallel_merge_topk
from sharded_faiss.observability.metrics import PipelineStats, StageTimes, Timer
from sharded_faiss.rerank.bm25 import BM25Index
from sharded_faiss.shard.storage import ShardStore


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
# Shard replies under --timeout-s. One tag for every batch keeps each shard's replies
# in send order (MPI does not reorder messages from one rank on one tag), so a late
# reply is always received before that shard's next one; the batch id travels in the
# message instead of the tag.
_REPLY_TAG = 1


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



def _send_reply(comm, coordinator: int, batch_id: int, batch_results) -> None:
    """Shard side of _gather_with_timeout(): returns once rank 0 has the data or MPI
    has buffered it."""
    comm.send((batch_id, batch_results), dest=coordinator, tag=_REPLY_TAG)


def _gather_with_timeout(comm, shard_ranks: list[int], batch_id: int, timeout_s: float,
                         owed: dict[int, int]) -> dict[int, object]:
    """Collect batch_id's replies until the deadline; {rank: candidate lists | None}.

    Matched probes (improbe + Message.recv) replace irecv: nothing is left pending to
    cancel, and each receive is sized from the message, where mpi4py's irecv uses a
    fixed 32 KiB buffer that a micro-batch of 64 queries at m = 50 already exceeds.
    owed[rank] counts that shard's replies that missed their deadline and have not
    been received yet; they arrive ahead of its current reply and are dropped here.
    """
    results: dict[int, object] = {}
    waiting = set(shard_ranks)
    deadline = time.perf_counter() + timeout_s
    while waiting and time.perf_counter() < deadline:
        for rank in list(waiting):
            msg = comm.improbe(source=rank, tag=_REPLY_TAG)
            if msg is None:
                continue
            reply_batch, data = msg.recv()
            if reply_batch == batch_id:
                results[rank] = data
                waiting.discard(rank)
            else:
                owed[rank] -= 1
        if waiting:
            time.sleep(1e-5)

    for rank in waiting:
        results[rank] = None  # straggler excluded from this batch's merge
        owed[rank] += 1
    return results


def _drain_late_replies(comm, owed: dict[int, int]) -> None:
    """Receive and drop every reply that missed its deadline, so that no shard is
    left blocked in _send_reply() when the stop signal is broadcast."""
    for rank, count in owed.items():
        for _ in range(count):
            comm.recv(source=rank, tag=_REPLY_TAG)
        owed[rank] = 0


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
    gold_cfg = IndexConfig(
        kind="flat", dim=int(gold_vecs_arr.shape[1]), metric="ip"
    )
    gold = build_index(gold_cfg, gold_vecs_arr, ids=gold_ids_arr)

    reranker: BM25Index | None = None
    if args.use_rerank:
        reranker = BM25Index.build(all_texts, gold_ids_arr.tolist())

    query_texts = _load_query_texts(args.index_root, args.index_root / "shard_0000",
                                    args.queries, args.seed)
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

        # While Stage 2 searches B_i, Stage 1 encodes B_{i+1} and Stages 3-4 merge and
        # rerank B_{i-1}. Torch and FAISS release the GIL inside their kernels, which is
        # what lets these threads overlap.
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
    late_replies_owed = dict.fromkeys(shard_ranks, 0)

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
            raw = _gather_with_timeout(comm, shard_ranks, batch_id, args.timeout_s,
                                       late_replies_owed)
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

        # Same decomposition as standalone, but Stage 2 runs on the shard ranks: while
        # this thread is inside the collectives for B_i, the encoder works on B_{i+1}
        # and the merger on B_{i-1}.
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

    _drain_late_replies(comm, late_replies_owed)
    # nq = 0 tells the shard ranks to leave their loop; they answer with one
    # final gather so every rank issues the same collective sequence.
    comm.bcast(0, root=topo.coordinator_rank)
    comm.gather(None, root=topo.coordinator_rank)

    recalls = _recalls_in_order(gold, args.k, q_vecs_by_batch, final_ids)
    _report(args, "mpi", ps, recalls, latencies_ms, device)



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



def _run_mpi_shard(
    comm, topo: MpiTopology, args: argparse.Namespace, shard_index
) -> None:
    """Shard rank loop: receive each micro-batch, search it with one batched FAISS call,
    and return the candidate lists by gather(), or by _send_reply() when the straggler
    timeout is enabled. nq == 0 ends the loop."""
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

        br = batch_search_topk(shard_index, q_vecs, args.m)
        batch_results = [
            CandidateList(ids=br.ids[qi], scores=br.scores[qi])
            for qi in range(br.nq)
        ]

        if args.timeout_s > 0:
            # Point-to-point, because rank 0 collects this round with
            # _gather_with_timeout(), not a collective (see the module docstring).
            _send_reply(comm, topo.coordinator_rank, batch_id, batch_results)
        else:
            comm.gather(batch_results, root=topo.coordinator_rank)

        batch_id += 1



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

    shard_index = None
    if topo.is_shard_rank:
        shard_dir = args.index_root / f"shard_{topo.shard_id:04d}"
        shard_index = load_index(shard_dir / "faiss.index")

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
        gold_cfg = IndexConfig(
            kind="flat", dim=int(gold_vecs.shape[1]), metric="ip"
        )
        gold = build_index(gold_cfg, gold_vecs, ids=gold_ids)

        query_texts = _load_query_texts(
            args.index_root,
            args.index_root / "shard_0000",
            args.queries,
            args.seed,
        )

    if topo.is_coordinator:
        _run_mpi_coordinator(
            comm, topo, args, encoder, gold, query_texts, all_texts, gold_ids, world
        )
    else:
        _run_mpi_shard(comm, topo, args, shard_index)


if __name__ == "__main__":
    main()
