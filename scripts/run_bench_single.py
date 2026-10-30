"""Single-index baseline: embed a corpus, build one index, and time per-query search
and recall@k against an exact index over the same vectors.

    python scripts/run_bench_single.py --input-jsonl data/scifact.jsonl --index-kind ivf_flat
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from sharded_faiss.config import IndexConfig
from sharded_faiss.embed.encoder import Encoder
from sharded_faiss.index.faiss_factory import build_index
from sharded_faiss.index.search import search_topk
from sharded_faiss.io import read_jsonl
from sharded_faiss.observability.metrics import Timer


def recall_at_k(gold: np.ndarray, got: np.ndarray, k: int) -> float:
    g = set(map(int, gold[:k]))
    if not g:
        return 0.0
    return len(g.intersection(set(map(int, got[:k])))) / float(k)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-jsonl", type=Path, required=True)
    ap.add_argument("--model", type=str, default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--m", type=int, default=50)
    ap.add_argument("--queries", type=int, default=200, help="How many queries (sampled from corpus texts)")
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--index-kind", type=str, default="ivf_flat", choices=["flat", "ivf_flat", "hnsw_flat", "ivf_pq"])
    ap.add_argument("--dim", type=int, default=384)
    ap.add_argument("--metric", type=str, default="ip", choices=["ip", "l2"])
    ap.add_argument("--nlist", type=int, default=4096)
    ap.add_argument("--nprobe", type=int, default=16)
    args = ap.parse_args()

    rows = read_jsonl(args.input_jsonl)
    ids = np.array([int(r["id"]) for r in rows], dtype=np.int64)
    texts = [str(r["text"]) for r in rows]

    rng = np.random.default_rng(args.seed)
    q_idx = rng.choice(len(texts), size=min(args.queries, len(texts)), replace=False)
    queries = [texts[i] for i in q_idx]

    enc = Encoder(model_name=args.model)
    with Timer() as t_embed:
        vectors = enc.encode_texts(texts, batch_size=args.batch_size)
    print(f"Encoded corpus: n={len(texts)} dim={vectors.shape[1]} in {t_embed.dt:.3f}s")

    cfg = IndexConfig(
        kind=args.index_kind,
        dim=args.dim,
        metric=args.metric,
        nlist=args.nlist,
        nprobe=args.nprobe,
    )
    with Timer() as t_build:
        index = build_index(cfg, vectors, ids=ids)
    print(f"Built index: ntotal={index.ntotal} in {t_build.dt:.3f}s")

    gold_cfg = IndexConfig(
        kind="flat", dim=args.dim, metric=args.metric
    )
    gold = build_index(gold_cfg, vectors, ids=ids)

    times = []
    recalls = []
    # The exact search that computes recall is evaluation, not serving, and is
    # excluded from the QPS below.
    eval_overhead_s = 0.0
    with Timer() as t_qembed:
        q_vecs = enc.encode_texts(queries, batch_size=args.batch_size)
    print(f"Encoded queries: n={len(queries)} in {t_qembed.dt:.3f}s")

    t0 = time.perf_counter()
    for qi in range(len(queries)):
        qv = q_vecs[qi]
        with Timer() as t1:
            got = search_topk(index, qv, args.m).ids
        with Timer() as tev:
            gold_ids = search_topk(gold, qv, args.k).ids
            recalls.append(recall_at_k(gold_ids, got, args.k))
        eval_overhead_s += tev.dt
        times.append(t1.dt)
    dt = max(0.0, (time.perf_counter() - t0) - eval_overhead_s)

    times_np = np.array(times)
    print(
        "Single-node results:",
        f"q={len(queries)}",
        f"mean_recall@{args.k}={float(np.mean(recalls)):.4f}",
        f"p50_ms={float(np.percentile(times_np, 50))*1000:.2f}",
        f"p95_ms={float(np.percentile(times_np, 95))*1000:.2f}",
        f"p99_ms={float(np.percentile(times_np, 99))*1000:.2f}",
        f"QPS={len(queries)/dt:.1f}",
        f"eval_overhead_ms={eval_overhead_s*1000:.1f}",
    )


if __name__ == "__main__":
    main()

