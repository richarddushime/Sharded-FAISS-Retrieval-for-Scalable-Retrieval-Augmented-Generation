"""The QPS scaling law fitted in scripts/run_bench.py.

The proposal models throughput as QPS ~= S / (alpha*log S + beta*RTT + gamma).
These tests feed the fitter data generated from known coefficients and check it
recovers them — and, just as importantly, that it refuses to invent a beta when
the runs span only one network condition.
"""
from __future__ import annotations

import numpy as np
import pytest
from run_bench import BenchResult, fit_scaling_law  # scripts/ added to path in conftest


def _result(shards: int, qps: float, rtt_ms: float = 0.0) -> BenchResult:
    return BenchResult(
        mode="test", shards=shards, queries=100, k=10, m=50,
        merge_threads=1, use_rerank=False, mean_recall_at_k=1.0,
        p50_ms=1.0, p95_ms=1.0, p99_ms=1.0, qps=qps, rtt_ms=rtt_ms,
    )


def _synthesise(shard_list, rtt_list, alpha, beta, gamma):
    """Invert the model to produce QPS values that fit exactly."""
    return [
        _result(s, s / (alpha * np.log(s) + beta * rtt + gamma), rtt)
        for rtt in rtt_list
        for s in shard_list
    ]


def test_recovers_alpha_and_gamma_from_a_local_sweep() -> None:
    rows = _synthesise([1, 2, 4, 8, 16], [0.0], alpha=0.002, beta=0.0, gamma=0.0005)
    fit = fit_scaling_law(rows)
    assert fit["alpha"] == pytest.approx(0.002, rel=1e-6)
    assert fit["gamma"] == pytest.approx(0.0005, rel=1e-6)


def test_beta_is_reported_as_zero_when_rtt_never_varies() -> None:
    """beta is unidentifiable from a single RTT condition — it is collinear with
    the intercept. Reporting 0.0 is honest; fitting a number would not be."""
    fit = fit_scaling_law(_synthesise([1, 2, 4, 8], [0.0], 0.002, 0.0, 0.0005))
    assert fit["beta"] == 0.0


def test_recovers_beta_once_runs_span_multiple_rtt_conditions() -> None:
    """This is what scripts/wan_emulation.sh exists to make possible."""
    rows = _synthesise([1, 2, 4, 8], [0.0, 50.0, 100.0], alpha=0.002, beta=1e-5, gamma=0.0005)
    fit = fit_scaling_law(rows)
    assert fit["alpha"] == pytest.approx(0.002, rel=1e-4)
    assert fit["beta"] == pytest.approx(1e-5, rel=1e-4)
    assert fit["gamma"] == pytest.approx(0.0005, rel=1e-4)


def test_too_few_points_returns_no_fit_rather_than_a_bogus_one() -> None:
    assert fit_scaling_law([_result(1, 100.0)]) == {}


def test_degenerate_rows_are_excluded() -> None:
    """Zero-QPS rows (a crashed or skipped configuration) must not enter the fit."""
    rows = _synthesise([1, 2, 4, 8], [0.0], 0.002, 0.0, 0.0005) + [_result(16, 0.0)]
    assert fit_scaling_law(rows)["alpha"] == pytest.approx(0.002, rel=1e-6)
