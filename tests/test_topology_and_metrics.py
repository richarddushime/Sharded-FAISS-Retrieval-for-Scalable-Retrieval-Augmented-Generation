"""MPI rank roles and the pipeline-overlap accounting.

The overlap numbers are the paper's evidence for task parallelism, so the
arithmetic that produces them is pinned here rather than trusted.
"""
from __future__ import annotations

import pytest

from sharded_faiss.distributed.mpi_topology import MpiTopology
from sharded_faiss.observability.metrics import PipelineStats, StageTimes, Timer


# ── topology ──────────────────────────────────────────────────────────────
def test_rank_zero_is_the_coordinator_and_not_a_shard() -> None:
    t = MpiTopology(world_size=5, world_rank=0, shard_count=4)
    assert t.is_coordinator and not t.is_shard_rank and t.shard_id is None


@pytest.mark.parametrize("rank,expected_shard", [(1, 0), (2, 1), (4, 3)])
def test_shard_ranks_are_offset_by_the_coordinator(rank, expected_shard) -> None:
    t = MpiTopology(world_size=5, world_rank=rank, shard_count=4)
    assert t.is_shard_rank and t.shard_id == expected_shard and not t.is_coordinator


def test_shard_ids_cover_every_shard_exactly_once() -> None:
    ids = [MpiTopology(5, r, 4).shard_id for r in range(1, 5)]
    assert sorted(ids) == [0, 1, 2, 3]


def test_validate_accepts_one_coordinator_plus_s_shards() -> None:
    MpiTopology(world_size=5, world_rank=0, shard_count=4).validate()


@pytest.mark.parametrize("world_size", [4, 6])
def test_validate_rejects_a_mismatched_launch(world_size) -> None:
    """mpirun -np S (instead of S+1) is the single most common launch mistake;
    failing loudly beats silently benchmarking the wrong topology."""
    with pytest.raises(ValueError):
        MpiTopology(world_size=world_size, world_rank=0, shard_count=4).validate()


# ── metrics ───────────────────────────────────────────────────────────────
def test_stage_times_add_componentwise() -> None:
    a = StageTimes(encode_s=1.0, search_s=2.0, merge_s=0.5)
    b = StageTimes(encode_s=0.5, search_s=1.0, rerank_s=0.25)
    total = a + b
    assert (total.encode_s, total.search_s, total.merge_s, total.rerank_s) == (1.5, 3.0, 0.5, 0.25)


def test_sequential_sum_covers_all_six_stages() -> None:
    st = StageTimes(1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
    assert st.sequential_sum_s == pytest.approx(6.0)


def test_overlap_savings_is_sequential_sum_minus_wall() -> None:
    stats = PipelineStats()
    stats.add(StageTimes(encode_s=1.0, search_s=2.0, merge_s=1.0))
    stats.wall_s = 2.5
    assert stats.overlap_savings_s == pytest.approx(1.5)
    assert stats.pipeline_speedup == pytest.approx(4.0 / 2.5)


def test_overlap_savings_cannot_go_negative() -> None:
    """Wall time above the stage sum means the pipeline did not help; that is
    reported as zero savings rather than a negative 'speedup'."""
    stats = PipelineStats()
    stats.add(StageTimes(encode_s=1.0))
    stats.wall_s = 5.0
    assert stats.overlap_savings_s == 0.0


def test_report_is_per_query_normalised() -> None:
    stats = PipelineStats()
    for _ in range(4):
        stats.add(StageTimes(encode_s=0.01, search_s=0.02))
    stats.wall_s = 0.08
    r = stats.report()
    assert r["queries"] == 4
    assert r["encode_ms_avg"] == pytest.approx(10.0)
    assert r["qps"] == pytest.approx(50.0)


def test_report_on_an_empty_run_does_not_divide_by_zero() -> None:
    assert PipelineStats().report()["qps"] == pytest.approx(0.0)


def test_timer_measures_elapsed_time() -> None:
    with Timer() as t:
        sum(range(200_000))
    assert t.dt > 0.0


def test_report_exposes_every_stage_that_enters_sequential_sum() -> None:
    """Regression: fanout_s and gather_s counted toward sequential_sum_s but were
    absent from report(), so a printed breakdown could not be reconciled with the
    overlap arithmetic derived from it."""
    stats = PipelineStats()
    stats.add(StageTimes(encode_s=0.01, fanout_s=0.002, search_s=0.02,
                         gather_s=0.003, merge_s=0.001, rerank_s=0.004))
    stats.wall_s = 0.03
    r = stats.report()

    breakdown = sum(
        r[f"{stage}_ms_avg"]
        for stage in ("encode", "fanout", "search", "gather", "merge", "rerank")
    )
    assert breakdown == pytest.approx(stats.sequential_sum_s * 1000)
