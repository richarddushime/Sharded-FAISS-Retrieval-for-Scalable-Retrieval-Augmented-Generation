"""
Stage timing and pipeline overlap accounting.

StageTimes records per-stage wall-clock seconds for one query (or one batch).
PipelineStats aggregates across all queries and computes how much wall time
was saved by running the 4-stage pipeline (encode ∥ search ∥ merge ∥ rerank)
concurrently vs. sequentially.

    overlap_savings = max(0, sum_of_stage_times - actual_wall_time)

A positive overlap_savings value is direct evidence that task parallelism
reduced end-to-end latency.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field


@dataclass
class StageTimes:
    """Per-query (or per-batch) wall-clock seconds for each pipeline stage."""
    encode_s: float = 0.0    # Stage 1: transformer neural-net inference
    fanout_s: float = 0.0    # Stage 2a: MPI broadcast of query vectors
    search_s: float = 0.0    # Stage 2b: FAISS ANN (IVF/HNSW) on shard ranks
    gather_s: float = 0.0    # Stage 2c: MPI gather of candidate lists
    merge_s: float = 0.0     # Stage 3: heap merge (parallel_merge_topk)
    rerank_s: float = 0.0    # Stage 4: BM25 lexical reranking

    @property
    def sequential_sum_s(self) -> float:
        return (
            self.encode_s
            + self.fanout_s
            + self.search_s
            + self.gather_s
            + self.merge_s
            + self.rerank_s
        )

    def __add__(self, other: StageTimes) -> StageTimes:
        return StageTimes(
            encode_s=self.encode_s + other.encode_s,
            fanout_s=self.fanout_s + other.fanout_s,
            search_s=self.search_s + other.search_s,
            gather_s=self.gather_s + other.gather_s,
            merge_s=self.merge_s + other.merge_s,
            rerank_s=self.rerank_s + other.rerank_s,
        )


@dataclass
class PipelineStats:
    """
    Aggregated timing across all queries; computes pipeline overlap savings.

    sequential_sum_s: what total time would be if all stages ran one-after-another
    wall_s:           actual elapsed wall clock time with pipeline overlap
    overlap_savings_s = sequential_sum_s - wall_s  (positive = task parallelism helped)
    pipeline_speedup  = sequential_sum_s / wall_s   (> 1.0 means pipeline was beneficial)
    """
    totals: StageTimes = field(default_factory=StageTimes)
    wall_s: float = 0.0
    query_count: int = 0

    def add(self, st: StageTimes) -> None:
        self.totals = self.totals + st
        self.query_count += 1

    @property
    def sequential_sum_s(self) -> float:
        return self.totals.sequential_sum_s

    @property
    def overlap_savings_s(self) -> float:
        return max(0.0, self.sequential_sum_s - self.wall_s)

    @property
    def pipeline_speedup(self) -> float:
        if self.wall_s <= 0:
            return 1.0
        return self.sequential_sum_s / self.wall_s

    def report(self) -> dict[str, float]:
        q = max(1, self.query_count)
        return {
            "queries": float(self.query_count),
            "wall_s": self.wall_s,
            "qps": self.query_count / max(self.wall_s, 1e-9),
            # per-query averages (ms)
            "encode_ms_avg": self.totals.encode_s / q * 1000,
            # fanout/gather are the MPI collectives. They contribute to
            # sequential_sum_s, so reporting them keeps the printed stage
            # breakdown reconcilable with the overlap arithmetic.
            "fanout_ms_avg": self.totals.fanout_s / q * 1000,
            "search_ms_avg": self.totals.search_s / q * 1000,
            "gather_ms_avg": self.totals.gather_s / q * 1000,
            "merge_ms_avg": self.totals.merge_s / q * 1000,
            "rerank_ms_avg": self.totals.rerank_s / q * 1000,
            # pipeline accounting
            "sequential_sum_s": self.sequential_sum_s,
            "overlap_savings_s": self.overlap_savings_s,
            "pipeline_speedup": self.pipeline_speedup,
        }

    def print_report(self, prefix: str = "") -> None:
        r = self.report()
        tag = f"[{prefix}] " if prefix else ""
        print(
            f"{tag}pipeline report:"
            f"  queries={int(r['queries'])}"
            f"  QPS={r['qps']:.1f}"
            f"  wall={r['wall_s']*1000:.1f}ms"
            f"  seq_sum={r['sequential_sum_s']*1000:.1f}ms"
            f"  overlap_savings={r['overlap_savings_s']*1000:.1f}ms"
            f"  speedup={r['pipeline_speedup']:.2f}x"
        )
        print(
            f"{tag}  stage_avg:"
            f"  encode={r['encode_ms_avg']:.2f}ms"
            f"  fanout={r['fanout_ms_avg']:.2f}ms"
            f"  search={r['search_ms_avg']:.2f}ms"
            f"  gather={r['gather_ms_avg']:.2f}ms"
            f"  merge={r['merge_ms_avg']:.2f}ms"
            f"  rerank={r['rerank_ms_avg']:.2f}ms"
        )


class Timer:
    """Context-manager stopwatch; stores elapsed time in .dt after __exit__."""

    def __init__(self) -> None:
        self._t0 = 0.0
        self.dt = 0.0

    def __enter__(self) -> Timer:
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:  # type: ignore[no-untyped-def]
        self.dt = time.perf_counter() - self._t0
