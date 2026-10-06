"""
run_bench.py — standalone sharded retrieval benchmark with per-stage timing.

Runs bench_sharded_standalone across a list of shard counts, measures
per-stage latencies (encode / search / merge / rerank), fits a QPS scaling
law, and emits JSONL results + a timing breakdown table.

Per-stage timing shows the contribution of each pipeline stage and, when
combined with run_bench_mpi.py (pipeline mode), can be compared against the
pipeline overlap savings to quantify the benefit of task parallelism.
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from sharded_faiss.embed.encoder import Encoder
from sharded_faiss.index.faiss_factory import build_index, load_index, set_faiss_threads
from sharded_faiss.index.search import search_topk
from sharded_faiss.merge.topk import CandidateList, parallel_merge_topk
from sharded_faiss.observability.metrics import PipelineStats, StageTimes, Timer
from sharded_faiss.rerank.bm25 import BM25Index
from sharded_faiss.shard.storage import ShardStore


@dataclass
class BenchResult:
    mode: str
    shards: int
    queries: int
    k: int
    m: int
    merge_threads: int
    use_rerank: bool
    mean_recall_at_k: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    qps: float
    # per-stage averages (ms)
    encode_ms_avg: float = 0.0
    search_ms_avg: float = 0.0
    merge_ms_avg: float = 0.0
    rerank_ms_avg: float = 0.0
    sequential_sum_ms: float = 0.0
    eval_overhead_ms_avg: float = 0.0
    rtt_ms: float = 0.0  # emulated network RTT this run was collected under (0 = local)


def recall_at_k(gold: np.ndarray, got: np.ndarray, k: int) -> float:
    g = set(map(int, gold[:k]))
    if not g:
        return 0.0
    return len(g.intersection(set(map(int, got[:k])))) / float(k)


def bench_sharded_standalone(
    *,
    index_root: Path,
    shards: int,
    model: str,
    batch_size: int,
    k: int,
    m: int,
    queries: int,
    seed: int,
    merge_threads: int = 1,
    use_rerank: bool = False,
    omp_threads: int = 0,
    rtt_ms: float = 0.0,
) -> BenchResult:
    if omp_threads > 0:
        set_faiss_threads(omp_threads)

    encoder = Encoder(model_name=model)
    shard_indexes, all_ids, all_vecs, all_texts = [], [], [], []
    for sid in range(shards):
        shard_dir = index_root / f"shard_{sid:04d}"
        shard_indexes.append(load_index(shard_dir / "faiss.index"))
        store = ShardStore(shard_dir=shard_dir)
        ids, vecs = store.load_ids_vectors()
        all_ids.append(ids)
        all_vecs.append(vecs)
        texts = [
            json.loads(line)["text"]
            for line in (shard_dir / "meta.jsonl").read_text().splitlines()
        ]
        all_texts.extend(texts)

    gold_ids_arr = np.concatenate(all_ids).astype(np.int64)
    gold_vecs_arr = np.concatenate(all_vecs).astype(np.float32)
    gold_cfg = __import__("sharded_faiss.config").config.IndexConfig(
        kind="flat", dim=int(gold_vecs_arr.shape[1]), metric="ip"
    )
    gold = build_index(gold_cfg, gold_vecs_arr, ids=gold_ids_arr)

    reranker: BM25Index | None = None
    if use_rerank:
        reranker = BM25Index.build(all_texts, gold_ids_arr.tolist())

    meta0 = (index_root / "shard_0000" / "meta.jsonl").read_text().splitlines()
    rng = np.random.default_rng(seed)
    q_lines = rng.choice(meta0, size=min(queries, len(meta0)), replace=False)
    q_texts = [json.loads(line)["text"] for line in q_lines]

    # Encoder is lazy: without this call the first encode would also time the
    # multi-second model load. Encoding runs in bulk before t_start, so the QPS
    # reported below is retrieval-only (search + merge + rerank).
    encoder.encode_texts(q_texts[:batch_size], batch_size=batch_size)
    with Timer() as t_enc:
        q_vecs = encoder.encode_texts(q_texts, batch_size=batch_size)
    enc_per_q = t_enc.dt / max(len(q_texts), 1)

    ps = PipelineStats()
    recalls, per_q = [], []
    eval_overhead_s = 0.0  # exact gold-index search for recall@k; not part of the
                            # production pipeline — excluded from per-query latency
                            # and QPS so the shard-count scaling curve isn't masked
                            # by a fixed O(N) eval cost that doesn't shrink with S.
    t_start = time.perf_counter()

    for qi in range(q_vecs.shape[0]):
        q0 = time.perf_counter()
        qv = q_vecs[qi]

        with Timer() as ts:
            cand_lists = []
            for sidx in shard_indexes:
                sr = search_topk(sidx, qv, m)
                cand_lists.append(CandidateList(ids=sr.ids, scores=sr.scores))

        with Timer() as tm:
            merged = parallel_merge_topk(cand_lists, k, merge_threads)

        with Timer() as tr:
            if reranker is not None:
                final_ids = reranker.rerank(q_texts[qi], merged.ids.tolist(), k)
                final_ids_arr = np.array(final_ids, dtype=np.int64)
            else:
                final_ids_arr = merged.ids[:k]

        with Timer() as tev:
            gold_docids = search_topk(gold, qv, k).ids
            recalls.append(recall_at_k(gold_docids, final_ids_arr, k))
        eval_overhead_s += tev.dt
        per_q.append(time.perf_counter() - q0 - tev.dt)

        st = StageTimes(
            encode_s=enc_per_q,
            search_s=ts.dt,
            merge_s=tm.dt,
            rerank_s=tr.dt,
        )
        ps.add(st)

    total = max(0.0, (time.perf_counter() - t_start) - eval_overhead_s)
    ps.wall_s = total

    lat = np.array(per_q, dtype=np.float64)
    rpt = ps.report()
    return BenchResult(
        mode="sharded_standalone",
        shards=shards,
        queries=int(q_vecs.shape[0]),
        k=k,
        m=m,
        merge_threads=merge_threads,
        use_rerank=use_rerank,
        mean_recall_at_k=float(np.mean(recalls)),
        p50_ms=float(np.percentile(lat, 50)) * 1000.0,
        p95_ms=float(np.percentile(lat, 95)) * 1000.0,
        p99_ms=float(np.percentile(lat, 99)) * 1000.0,
        qps=float(len(per_q) / total) if total > 0 else 0.0,
        encode_ms_avg=rpt["encode_ms_avg"],
        search_ms_avg=rpt["search_ms_avg"],
        merge_ms_avg=rpt["merge_ms_avg"],
        rerank_ms_avg=rpt["rerank_ms_avg"],
        sequential_sum_ms=rpt["sequential_sum_s"] * 1000 / max(len(per_q), 1),
        eval_overhead_ms_avg=eval_overhead_s * 1000 / max(len(per_q), 1),
        rtt_ms=rtt_ms,
    )


def fit_scaling_law(results: list[BenchResult]) -> dict[str, float]:
    """Fit S/QPS ≈ alpha*log(S) + beta*RTT + gamma.

    beta (the network-RTT term from the proposal's QPS ≈ S/(alpha*logS +
    beta*RTT) model) is only identifiable when the input results span more
    than one RTT condition — e.g. combining local runs (rtt_ms=0) with runs
    collected under scripts/wan_emulation.sh at different added latencies.
    With fewer than 3 points or a single RTT condition (the common case for
    local-only sweeps), beta can't be separated from the intercept, so it's
    reported as 0.0 and this falls back to the 2-parameter local fit
    S/QPS ≈ alpha*log(S) + gamma.
    """
    pts = [(r.shards, r.qps, r.rtt_ms) for r in results if r.qps > 0 and r.shards > 0]
    if len(pts) < 2:
        return {}
    s = np.array([p[0] for p in pts], dtype=np.float64)
    qps = np.array([p[1] for p in pts], dtype=np.float64)
    rtt = np.array([p[2] for p in pts], dtype=np.float64)
    y = s / qps

    if len(pts) >= 3 and float(np.ptp(rtt)) > 1e-9:
        A = np.column_stack([np.log(s), rtt, np.ones_like(s)])
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        return {"alpha": float(coef[0]), "beta": float(coef[1]), "gamma": float(coef[2])}

    A = np.column_stack([np.log(s), np.ones_like(s)])
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    return {"alpha": float(coef[0]), "beta": 0.0, "gamma": float(coef[1])}


def _print_table(rows: list[BenchResult]) -> None:
    hdr = (
        f"{'Shards':>6}  {'Recall':>7}  {'p50ms':>6}  {'p99ms':>6}  {'QPS':>7}  "
        f"{'enc_ms':>7}  {'srch_ms':>7}  {'merg_ms':>7}  {'rerank_ms':>9}  {'seq_sum_ms':>10}"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        print(
            f"{r.shards:>6}  {r.mean_recall_at_k:>7.4f}  {r.p50_ms:>6.2f}  "
            f"{r.p99_ms:>6.2f}  {r.qps:>7.1f}  "
            f"{r.encode_ms_avg:>7.3f}  {r.search_ms_avg:>7.3f}  "
            f"{r.merge_ms_avg:>7.3f}  {r.rerank_ms_avg:>9.3f}  "
            f"{r.sequential_sum_ms:>10.3f}"
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index-base", type=Path, default=Path("indexes"))
    ap.add_argument("--dataset", type=str, default="scifact")
    ap.add_argument("--shards-list", type=str, default="1,2,4")
    ap.add_argument("--model", type=str, default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--m", type=int, default=50)
    ap.add_argument("--queries", type=int, default=200)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--merge-threads", type=int, default=4,
                    help="Threads for parallel_merge_topk")
    ap.add_argument("--use-rerank", action="store_true", default=False,
                    help="Enable BM25 Stage-4 reranking")
    ap.add_argument("--omp-threads", type=int, default=0,
                    help="FAISS OpenMP threads (0 = FAISS default)")
    ap.add_argument("--rtt-ms", type=float, default=0.0,
                    help="Emulated network RTT this run is collected under "
                         "(0 = local; set to match scripts/wan_emulation.sh when "
                         "emulating WAN, so fit_scaling_law can recover beta)")
    ap.add_argument("--out", type=Path, default=Path("results/bench.jsonl"))
    args = ap.parse_args()

    shards_list = [int(x.strip()) for x in args.shards_list.split(",") if x.strip()]
    args.out.parent.mkdir(parents=True, exist_ok=True)

    rows: list[BenchResult] = []
    for s in shards_list:
        index_root = args.index_base / args.dataset / f"s{s}"
        if not index_root.exists():
            raise SystemExit(
                f"Missing index root {index_root}. "
                f"Build it: scripts/build_index.py --out {index_root} --shards {s}"
            )
        r = bench_sharded_standalone(
            index_root=index_root,
            shards=s,
            model=args.model,
            batch_size=args.batch_size,
            k=args.k,
            m=args.m,
            queries=args.queries,
            seed=args.seed,
            merge_threads=args.merge_threads,
            use_rerank=args.use_rerank,
            omp_threads=args.omp_threads,
            rtt_ms=args.rtt_ms,
        )
        rows.append(r)
        with args.out.open("a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(r)) + "\n")
        print("Result:", r)

    print()
    _print_table(rows)

    fit = fit_scaling_law(rows)
    if fit:
        fit_path = args.out.with_suffix(".fit.json")
        fit_path.write_text(json.dumps(fit, indent=2), encoding="utf-8")
        beta = fit.get("beta", 0.0)
        note = "" if beta else "  (beta=0: single RTT condition, add --rtt-ms sweeps to fit it)"
        print(
            f"\nScaling law fit (QPS ≈ S/(α·logS + β·RTT + γ)):"
            f"  α={fit['alpha']:.4f}  β={beta:.4f}  γ={fit['gamma']:.4f}  → {fit_path}{note}"
        )


if __name__ == "__main__":
    main()
