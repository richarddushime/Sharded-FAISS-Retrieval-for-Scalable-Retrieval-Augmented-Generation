"""profile_pipeline.py — profile the retrieval pipeline with startup excluded.

A cProfile run over the whole benchmark script attributes roughly 38% of its
samples to `importlib` — the interpreter loading torch, transformers and faiss.
That is a real cost, but it is process startup rather than retrieval, and
reporting it as a pipeline hotspot would repeat the class of measurement error
this project documents elsewhere. This driver therefore imports everything and
warms the embedding model *before* the profiler is started, so the resulting
profile attributes time only to the steady-state query path.

    python profiling/scripts/profile_pipeline.py --shards 4 --queries 200 \
        --out profiling/results/pstats/pipeline_s4.pstats
"""
from __future__ import annotations

import argparse
import cProfile
import os
import pstats
import sys
import time
from pathlib import Path

# The benchmark constructs its own Encoder, which contacts the Hugging Face hub
# to revalidate the cached model. In a naive profile that shows up as ~55% of
# samples in _ssl._SSLSocket.read -- network I/O, not retrieval. Pinning offline
# mode keeps the profile attributable to computation.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from pstats_paths import make_portable  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--shards", type=int, required=True)
    ap.add_argument("--queries", type=int, default=200)
    ap.add_argument("--dataset", default="scifact")
    ap.add_argument("--index-base", type=Path, default=REPO_ROOT / "indexes")
    ap.add_argument("--merge-threads", type=int, default=4)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    # Imports and model load happen here, outside the profiler's view.
    t0 = time.perf_counter()
    from run_bench import bench_sharded_standalone

    from sharded_faiss.embed.encoder import Encoder

    model = "sentence-transformers/all-MiniLM-L6-v2"
    Encoder(model_name=model).encode_texts(["warm up the model"], batch_size=1)
    startup_s = time.perf_counter() - t0
    print(f"startup (import + model warm-up, excluded from profile): {startup_s:.2f} s")

    index_root = args.index_base / args.dataset / f"s{args.shards}"
    kwargs = dict(
        index_root=index_root, shards=args.shards, model=model, batch_size=64,
        k=10, m=50, queries=args.queries, seed=123,
        merge_threads=args.merge_threads, use_rerank=True, omp_threads=1,
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    profiler = cProfile.Profile()
    t1 = time.perf_counter()
    profiler.enable()
    result = bench_sharded_standalone(**kwargs)
    profiler.disable()
    wall_s = time.perf_counter() - t1
    make_portable(pstats.Stats(profiler)).dump_stats(str(args.out))

    print(f"profiled pipeline wall time: {wall_s:.2f} s "
          f"(recall@10={result.mean_recall_at_k:.4f}, QPS={result.qps:.1f})")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
