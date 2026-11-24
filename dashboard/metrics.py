"""The project's measured metrics (notebook Part E), computed from results/raw/.

Every value comes from a committed measurement file at request time; nothing here
is typed in. Formulas and series follow paper/gen_assets.py, which produces the
paper's figures from the same files. That module imports matplotlib at load time,
so the few formulas it defines are restated here rather than imported;
tests/test_dashboard_metrics.py checks the two agree.

live_recall() is the one exception to "stored results only": it reruns
run_bench.py's measurement loop on the real scifact shard indexes under indexes/.
"""
from __future__ import annotations

import json
import statistics as st
import threading
import time
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
RAW = REPO_ROOT / "results" / "raw"
INDEXES = REPO_ROOT / "indexes"

P_CORES = 4  # Apple M4 of the measurements: 4 performance + 6 efficiency cores
EMBED_DIM = 384  # all-MiniLM-L6-v2
BYTES_PER_VECTOR = {"ivf_flat": 1536, "ivf_sq8": 384, "flat": 1536}  # float32 vs 8-bit codes
SCALING_KINDS = (("ivf_sq8", "IVF-SQ8"), ("ivf_flat", "IVF-Flat"), ("flat", "Flat (exact)"))
COMM_PHASES = ("bcast", "allgather", "gather")
PIPELINE_STAGES = ("encode", "search", "fanout", "gather", "merge", "rerank")

# The parallel models of scaling_series() in paper/gen_assets.py, in its order.
MODELS: tuple[tuple[str, Callable[[dict], bool]], ...] = (
    ("Pure OpenMP (1 rank × p threads)", lambda r: r["ranks"] == 1),
    ("Pure MPI (p ranks × 1 thread)", lambda r: r["threads"] == 1),
    ("Hybrid (2 ranks × p/2 threads)", lambda r: r["ranks"] == 2),
    ("Hybrid (p/2 ranks × 2 threads)", lambda r: r["threads"] == 2),
)


def karp_flatt(speedup: float, p: int) -> float:
    """Experimentally determined serial fraction; growth with p signals overhead."""
    return (1.0 / speedup - 1.0 / p) / (1.0 - 1.0 / p)


def _jsonl(name: str) -> list[dict[str, Any]]:
    path = RAW / name
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def _group(rows: list[dict], *keys: str) -> dict[tuple, list[dict]]:
    out: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        out[tuple(r[k] for k in keys)].append(r)
    return out


def _spread(values: list[float]) -> dict[str, float]:
    return {"median": st.median(values), "min": min(values), "max": max(values)}


def recall_latency_throughput() -> dict[str, Any]:
    """E1-E3: per corpus and shard count, medians over the repeated sweep's runs,
    plus the scaling-law fit S/QPS ≈ α·log S + γ refitted on the QPS medians."""
    sweep = _jsonl("shard_sweep_repeated.jsonl")
    by = _group(sweep, "corpus", "shards")
    shards = sorted({r["shards"] for r in sweep})
    corpora = sorted({r["corpus"] for r in sweep})
    out: dict[str, Any] = {"shards": shards, "corpora": [], "runs": len(sweep),
                           "queries": sweep[0]["queries"], "k": sweep[0]["k"],
                           "m": sweep[0]["m"], "rerank": sweep[0]["use_rerank"]}
    for corpus in corpora:
        points = []
        for s in shards:
            rows = by[(corpus, s)]
            points.append({
                "shards": s, "reps": len(rows),
                "recall": st.median(r["mean_recall_at_k"] for r in rows),
                "p50_ms": _spread([r["p50_ms"] for r in rows]),
                "p95_ms": _spread([r["p95_ms"] for r in rows]),
                "p99_ms": _spread([r["p99_ms"] for r in rows]),
                "qps": _spread([r["qps"] for r in rows]),
            })
        s_arr = np.array(shards, dtype=float)
        y = s_arr / np.array([p["qps"]["median"] for p in points]) * 1e3  # S/QPS in ms
        X = np.column_stack([np.log(s_arr), np.ones_like(s_arr)])
        (alpha, gamma), *_ = np.linalg.lstsq(X, y, rcond=None)
        ss_tot = float(np.sum((y - y.mean()) ** 2))
        r2 = 1 - float(np.sum((y - X @ [alpha, gamma]) ** 2)) / ss_tot if ss_tot else 1.0
        out["corpora"].append({
            "corpus": corpus, "points": points,
            "fit": {"alpha_ms": float(alpha), "gamma_ms": float(gamma), "r2": r2,
                    "log_s": np.log(s_arr).tolist(), "s_over_qps_ms": y.tolist()},
        })
    return out


def _model_series(rows: list[dict], t1: float) -> list[dict[str, Any]]:
    series = []
    for label, keep in MODELS:
        pts = sorted((r for r in rows if keep(r)), key=lambda r: r["p"])
        series.append({
            "label": label,
            "points": [{
                "p": r["p"], "ranks": r["ranks"], "threads": r["threads"],
                "t": r["wall_median_s"],
                "speedup": t1 / r["wall_median_s"],
                "lo": t1 / max(r["wall_s"]), "hi": t1 / min(r["wall_s"]),
                "efficiency": t1 / r["wall_median_s"] / r["p"],
                "karp_flatt": karp_flatt(t1 / r["wall_median_s"], r["p"]) if r["p"] > 1 else None,
                "recall": r.get("recall_at_k"),
            } for r in pts],
        })
    return series


def strong_scaling() -> dict[str, Any]:
    """E4: speedup S(p) = T(1)/T(p), efficiency S(p)/p, Karp-Flatt e(p), per index kind."""
    kinds = []
    for kind, title in SCALING_KINDS:
        rows = _jsonl(f"scaling_{kind}.jsonl")
        t1 = next(r for r in rows if r["p"] == 1)["wall_median_s"]
        r0 = rows[0]
        kinds.append({"kind": kind, "title": title, "t1": t1, "queries": r0["queries"],
                      "n_docs": r0["n_docs"], "reps": r0["reps"],
                      "series": _model_series(rows, t1)})
    return {"kinds": kinds, "p_cores": P_CORES}


def weak_scaling() -> dict[str, Any]:
    """E5: weak-scaling efficiency T(1)/T(p) with the work per PE held fixed."""
    kinds = []
    for kind, title in SCALING_KINDS:
        path = RAW / f"weak_scaling_{kind}.jsonl"
        if not path.exists():
            continue
        rows = _jsonl(path.name)
        t1 = next(r for r in rows if r["p"] == 1)["wall_median_s"]
        per_pe = rows[0]["queries"] // max(1, rows[0]["p"])
        kinds.append({"kind": kind, "title": title, "t1": t1, "queries_per_pe": per_pe,
                      "series": _model_series(rows, t1)})
    return {"kinds": kinds, "p_cores": P_CORES}


def hardware_limits() -> dict[str, Any]:
    """E6: streamed memory bandwidth and the roofline of the scan kernel."""
    bw = _jsonl("bandwidth_probe.jsonl")
    ceil = {(r["kernel"], r["threads"]): r["gflop_s"]
            for r in json.loads((RAW / "compute_probe.json").read_text(encoding="utf-8"))["rows"]}
    points = []
    for kind, title in SCALING_KINDS:
        for r in _jsonl(f"scaling_{kind}.jsonl"):
            if r["ranks"] != 1 or r["threads"] not in (1, 10):
                continue
            vectors = r["n_docs"] if kind == "flat" else r["n_docs"] * r["nprobe"] / r["nlist"]
            flops = r["queries"] * vectors * 2 * EMBED_DIM
            points.append({"kind": kind, "title": title, "threads": r["threads"],
                           "intensity": 2 * EMBED_DIM / BYTES_PER_VECTOR[kind],
                           "gflop_s": flops / r["phases_median_pass_s"]["scan"] / 1e9})
    bw1 = bw[0]["aggregate_gb_s"]
    bw_max = max(b["aggregate_gb_s"] for b in bw)
    for p in points:
        roof_bw = bw1 if p["threads"] == 1 else bw_max
        roof_peak = ceil.get(("float32", p["threads"]))
        p["roof_gflop_s"] = min(roof_bw * p["intensity"], roof_peak) if roof_peak else None
    return {
        "bandwidth": [{"ranks": b["ranks"], "aggregate_gb_s": b["aggregate_gb_s"],
                       "per_rank_gb_s": b["per_rank_gb_s"]} for b in bw],
        "ceilings": [{"kernel": k, "threads": t, "gflop_s": v} for (k, t), v in sorted(ceil.items())],
        "roofline": points, "bw_1": bw1, "bw_max": bw_max, "p_cores": P_CORES,
    }


def mpi_cost() -> dict[str, Any]:
    """E7: rank 0's time per pass split into compute / collectives / merge (pure MPI,
    IVF-SQ8), and the Docker TCP-vs-shared-memory comparison."""
    sq8 = sorted((r for r in _jsonl("scaling_ivf_sq8.jsonl") if r["threads"] == 1),
                 key=lambda r: r["ranks"])
    breakdown = []
    for r in sq8:
        ph = r["phases_median_pass_s"]
        comm = sum(ph[k] for k in COMM_PHASES)
        breakdown.append({"ranks": r["ranks"], "compute_s": ph["coarse"] + ph["scan"],
                          "comm_s": comm, "merge_s": ph["merge"], "wall_s": r["wall_median_s"],
                          "comm_share": comm / r["wall_median_s"]})
    docker_rows = _jsonl("docker/scaling_docker_ivf_flat.jsonl")
    docker = _group(docker_rows, "topology", "ranks", "threads")
    configs = sorted({(rk, th) for (_, rk, th) in docker}, key=lambda c: (c[0] * c[1], c[0]))
    topologies = []
    for topo, name in (("docker-1container-shm", "one container, shared memory"),
                       ("docker-per-rank-tcp", "container per rank, TCP")):
        if (topo, 1, 1) not in docker:
            continue
        t1 = st.median(r["wall_median_s"] for r in docker[(topo, 1, 1)])
        points = []
        for rk, th in configs:
            runs = docker.get((topo, rk, th))
            if not runs:
                continue
            points.append({
                "ranks": rk, "threads": th, "launches": len(runs),
                "speedup": t1 / st.median(r["wall_median_s"] for r in runs),
                "comm_share": st.median(sum(r["phases_median_pass_s"][k] for k in COMM_PHASES)
                                        / r["wall_median_s"] for r in runs),
            })
        topologies.append({"topology": topo, "name": name, "points": points})
    return {"breakdown": breakdown, "docker": topologies}


def pipeline() -> dict[str, Any]:
    """E8: measured pipeline speedup T_seq/T_pipe against its bound Σt_i/max t_i, and
    the encoder measurements that explain the bound."""
    rows = _jsonl("pipeline_speedup.jsonl")
    modes = []
    for mode, label in (("standalone", "standalone (1 process)"), ("mpi", "MPI (S + 1 ranks)")):
        seq = [r for r in rows if r["mode"] == mode and r["schedule"] == "sequential"]
        pipe = [r for r in rows if r["mode"] == mode and r["schedule"] == "pipelined"]
        if not seq or not pipe:
            continue
        per_stage = {s: st.median(r[f"{s}_ms_avg"] for r in seq) for s in PIPELINE_STAGES}
        modes.append({
            "mode": mode, "label": label, "runs": len(seq),
            "t_seq_s": st.median(r["wall_s"] for r in seq),
            "t_pipe_s": st.median(r["wall_s"] for r in pipe),
            "measured": st.median(r["wall_s"] for r in seq) / st.median(r["wall_s"] for r in pipe),
            "bound": sum(per_stage.values()) / max(per_stage.values()),
            "stage_sum_over_wall": st.median(r["pipeline_speedup"] for r in pipe),
            "stages_ms": per_stage,
        })
    enc = _jsonl("encoder_scaling.jsonl")
    gpu_ms = next((r["ms_per_query"] for r in enc if r["device"] == "mps"), None)
    encoders = []
    for r in enc:
        if r["device"] == "mps":
            name = "GPU (MPS)"
        elif r["device"] == "cpu":
            name = f"{r['ranks']} CPU rank(s)"
        else:
            name = f"GPU + {r['ranks'] - 1} CPU ({r.get('gpu_share', 0):.0%} on GPU)"
        encoders.append({"name": name, "device": r["device"], "ms_per_query": r["ms_per_query"],
                         "vs_gpu": gpu_ms / r["ms_per_query"] if gpu_ms else None})
    return {"modes": modes, "encoders": encoders, "shards": rows[0]["shards"],
            "queries": rows[0]["queries"]}


SECTIONS: dict[str, Callable[[], dict[str, Any]]] = {
    "sweep": recall_latency_throughput,
    "strong": strong_scaling,
    "weak": weak_scaling,
    "hardware": hardware_limits,
    "mpi": mpi_cost,
    "pipeline": pipeline,
}


def all_metrics() -> dict[str, Any]:
    """Every section; a section whose result files are missing or malformed is reported
    as {"error": ...} instead of failing the others."""
    out: dict[str, Any] = {}
    for name, fn in SECTIONS.items():
        try:
            out[name] = fn()
        except (OSError, KeyError, ValueError, StopIteration, ZeroDivisionError,
                json.JSONDecodeError) as exc:
            out[name] = {"error": f"{type(exc).__name__}: {exc}"}
    return out


_live_lock = threading.Lock()


class Busy(RuntimeError):
    """Another live recomputation is running."""


def live_recall(n_queries: int = 200, seed: int = 123, k: int = 10, m: int = 50,
                merge_threads: int = 4) -> dict[str, Any]:
    """Rerun run_bench.py's measurement loop on the real scifact indexes for every
    built shard count: recall@k, per-query latency percentiles and QPS.

    Queries are stored shard-0 vectors (rows drawn as run_bench.py draws them), so no
    encoder model is needed; the exact-search check is excluded from latency and QPS.
    """
    from sharded_faiss.config import IndexConfig
    from sharded_faiss.index.faiss_factory import build_index, load_index
    from sharded_faiss.merge.topk import CandidateList, parallel_merge_topk
    from sharded_faiss.shard.storage import ShardStore

    if not _live_lock.acquire(blocking=False):
        raise Busy("a live recomputation is already running")
    try:
        results = []
        for root in sorted((INDEXES / "scifact").glob("s*"), key=lambda p: int(p.name[1:])):
            shard_dirs = sorted(root.glob("shard_*"))
            if not shard_dirs or not all((d / "faiss.index").exists() for d in shard_dirs):
                continue
            indexes, ids, vecs = [], [], []
            for d in shard_dirs:
                indexes.append(load_index(d / "faiss.index"))
                s_ids, s_vecs = ShardStore(shard_dir=d).load_ids_vectors()
                ids.append(s_ids)
                vecs.append(s_vecs.astype(np.float32))
            exact = build_index(IndexConfig(kind="flat", dim=vecs[0].shape[1], metric="ip"),
                                np.concatenate(vecs), ids=np.concatenate(ids).astype(np.int64))
            rows = np.random.default_rng(seed).choice(len(ids[0]), size=min(n_queries, len(ids[0])),
                                                      replace=False)
            recalls, latencies, eval_s = [], [], 0.0
            t_start = time.perf_counter()
            for q in vecs[0][rows]:
                t0 = time.perf_counter()
                lists = []
                for index in indexes:
                    scores, found = index.search(q[None, :], m)
                    lists.append(CandidateList(ids=found[0], scores=scores[0]))
                merged = parallel_merge_topk(lists, k, merge_threads)
                t_eval = time.perf_counter()
                truth = exact.search(q[None, :], k)[1][0]
                recalls.append(len(set(truth.tolist()) & set(merged.ids[:k].tolist())) / k)
                eval_s += time.perf_counter() - t_eval
                latencies.append(t_eval - t0)
            wall = time.perf_counter() - t_start - eval_s
            lat_ms = np.array(latencies) * 1e3
            p50, p95, p99 = np.percentile(lat_ms, [50, 95, 99])
            results.append({"shards": len(shard_dirs), "recall": float(np.mean(recalls)),
                            "p50_ms": float(p50), "p95_ms": float(p95), "p99_ms": float(p99),
                            "qps": len(latencies) / wall, "queries": len(latencies),
                            "latencies_ms": lat_ms.round(4).tolist()})
        return {"corpus": "scifact", "k": k, "m": m, "results": results}
    finally:
        _live_lock.release()
