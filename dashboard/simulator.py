"""Simulated live metrics stream.

There is no standing FAISS/MPI service in this project to poll for real
per-second telemetry -- scripts/run_bench*.py are batch jobs, not a server.
This module produces a plausible, continuously-updating tick that:

  1. is seeded from real run_bench.py results (results/raw/shard_sweep_repeated.jsonl)
     when they exist, so the baseline matches something actually measured;
  2. otherwise falls back to the proposal's own target operating region
     (paper/proposal.tex Table 1: recall>=0.92, p99<=50ms, QPS>=5k);
  3. responds to the control-plane state (nprobe, local_top_m, active shard
     set, timeout_s) through a small, transparent, documented causal model,
     so moving a slider visibly moves the charts.

Every value this module emits is clearly labelled "simulated" by the
frontend -- it is a demo/control-plane feel, not a claim of production
telemetry.
"""
from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass

from control_state import ControlState
from data_loader import load_bench_rows

# The proposal's own success thresholds (paper/proposal.tex Table 1,
# "Proposed sharded FAISS (target)" row, LAN deployment) -- exported so the
# dashboard can show whether the current live numbers actually clear them,
# not just display them in isolation.
PROPOSAL_TARGETS = {
    "recall10_min": 0.92,
    "p99_ms_max": 50.0,
    "qps_min": 5000.0,
}

# Fallback baseline: proposal's target operating region (Table 1, local/LAN).
_FALLBACK_BASELINE = {
    "qps": 6000.0,
    "p99_ms": 35.0,
    "recall10": 0.94,
    "encode_ms": 12.0,
    "search_ms": 8.0,
    "comms_ms": 6.0,
    "merge_ms": 3.0,
    "rerank_ms": 4.0,
}


def _seed_baseline() -> dict:
    rows = [r for r in load_bench_rows() if r.get("qps") and r.get("p99_ms")]
    if not rows:
        return dict(_FALLBACK_BASELINE)
    best = max(rows, key=lambda r: r.get("shards", 0))
    return {
        "qps": float(best.get("qps", _FALLBACK_BASELINE["qps"])),
        "p99_ms": max(0.5, float(best.get("p99_ms", _FALLBACK_BASELINE["p99_ms"]))),
        "recall10": float(best.get("mean_recall_at_k", _FALLBACK_BASELINE["recall10"])),
        "encode_ms": float(best.get("encode_ms_avg") or _FALLBACK_BASELINE["encode_ms"]),
        "search_ms": float(best.get("search_ms_avg") or _FALLBACK_BASELINE["search_ms"]),
        "comms_ms": _FALLBACK_BASELINE["comms_ms"],
        "merge_ms": float(best.get("merge_ms_avg") or _FALLBACK_BASELINE["merge_ms"]),
        "rerank_ms": float(best.get("rerank_ms_avg") or _FALLBACK_BASELINE["rerank_ms"]),
    }


@dataclass
class Tick:
    t: float
    qps: float
    p99_ms: float
    recall10: float
    recall100: float
    encode_ms: float
    search_ms: float
    comms_ms: float
    merge_ms: float
    rerank_ms: float
    memory_mb_per_node: float
    cost_per_query: float
    active_shards: int
    total_shards: int


class LiveSimulator:
    def __init__(self) -> None:
        self._baseline = _seed_baseline()
        self._rng = random.Random(42)
        self._t0 = time.time()

    def tick(self, state: ControlState) -> Tick:
        b = self._baseline
        n_active = max(1, len(state.active_shards))
        n_total = max(1, state.total_shards)
        def jitter(spread: float) -> float:
            return 1.0 + self._rng.uniform(-spread, spread)

        # nprobe: more clusters probed -> better recall, near-linear extra search cost
        nprobe_ratio = state.nprobe / 16.0
        # local_top_m: deeper local candidate lists -> better recall, more merge work
        m_ratio = state.local_top_m / 50.0
        # fewer active shards or a fast straggler cutoff -> fewer true neighbours reachable
        coverage = n_active / n_total
        timeout_penalty = 0.0 if state.timeout_s == 0 or state.timeout_s >= 0.2 else (0.2 - state.timeout_s)

        recall10 = max(0.05, min(0.995,
            b["recall10"] * (0.55 + 0.30 * math.log1p(nprobe_ratio) + 0.15 * math.log1p(m_ratio))
            * coverage - timeout_penalty
        )) * jitter(0.01)
        recall100 = max(recall10, min(0.999, recall10 + 0.04 + 0.02 * math.log1p(m_ratio))) * jitter(0.005)

        encode_ms = b["encode_ms"] * jitter(0.08)
        search_ms = b["search_ms"] * (0.5 + 0.5 * nprobe_ratio) * jitter(0.10)
        comms_ms = b["comms_ms"] * (0.4 + 0.6 * math.log1p(n_active)) * jitter(0.12)
        merge_ms = b["merge_ms"] * (0.4 + 0.6 * m_ratio) * (0.5 + 0.5 * math.log1p(n_active)) * jitter(0.10)
        rerank_ms = b["rerank_ms"] * jitter(0.10)
        # straggler cutoff trims the slowest shard's contribution to the tail
        p99_ms = (encode_ms + comms_ms + search_ms + merge_ms + rerank_ms) * jitter(0.15)
        if 0 < state.timeout_s < p99_ms / 1000.0:
            p99_ms = state.timeout_s * 1000.0 * jitter(0.05)

        # Use the stage-sum baseline (not b["p99_ms"]) as the ratio's reference point:
        # b["p99_ms"] may come straight from a historical run whose latency was measured
        # a completely different way (e.g. run_bench.py's single-threaded per-query loop,
        # sub-millisecond on a toy corpus) than the ms-scale stage times below, which are
        # either real per-stage averages or the fallback target region. Mixing the two
        # crushes QPS by orders of magnitude; comparing stage-sum to stage-sum stays consistent.
        baseline_stage_sum_ms = b["encode_ms"] + b["search_ms"] + b["comms_ms"] + b["merge_ms"] + b["rerank_ms"]
        latency_ratio = (baseline_stage_sum_ms + 1e-6) / (p99_ms + 1e-6)
        qps = max(1.0, b["qps"] * latency_ratio * (0.6 + 0.4 * coverage)) * jitter(0.06)

        memory_mb_per_node = (40.0 + 0.6 * state.nprobe + 0.3 * state.local_top_m) * jitter(0.03)
        cost_per_query = (state.cost_per_node_hour * n_active) / 3600.0 / max(qps, 1.0)

        return Tick(
            t=time.time() - self._t0,
            qps=qps,
            p99_ms=p99_ms,
            recall10=recall10,
            recall100=recall100,
            encode_ms=encode_ms,
            search_ms=search_ms,
            comms_ms=comms_ms,
            merge_ms=merge_ms,
            rerank_ms=rerank_ms,
            memory_mb_per_node=memory_mb_per_node,
            cost_per_query=cost_per_query,
            active_shards=n_active,
            total_shards=n_total,
        )
