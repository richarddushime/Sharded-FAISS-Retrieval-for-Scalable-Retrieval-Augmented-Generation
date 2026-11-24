"""Guards the dashboard's "Measured results" and mpiexec runner.

dashboard/metrics.py restates paper/gen_assets.py's formulas so the dashboard does not
need matplotlib; these tests check both compute the same numbers from results/raw/.
"""
from __future__ import annotations

import json
import shutil
import statistics as st
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "dashboard"))
metrics = pytest.importorskip("metrics")
mpi_run = pytest.importorskip("mpi_run")


@pytest.fixture(scope="module")
def gen_assets():
    pytest.importorskip("matplotlib")
    sys.path.insert(0, str(REPO_ROOT / "paper"))
    import gen_assets as module
    return module


def test_every_section_reads_its_results() -> None:
    errors = {k: v["error"] for k, v in metrics.all_metrics().items() if "error" in v}
    assert not errors


@pytest.mark.parametrize("kind", ["ivf_sq8", "ivf_flat", "flat"])
def test_strong_scaling_matches_paper(gen_assets, kind: str) -> None:
    t1_paper, paper_series = gen_assets.scaling_series(gen_assets.load_scaling(kind))
    ours = next(k for k in metrics.strong_scaling()["kinds"] if k["kind"] == kind)
    assert ours["t1"] == pytest.approx(t1_paper)
    assert len(ours["series"]) == len(paper_series)
    for mine, theirs in zip(ours["series"], paper_series, strict=True):
        assert [p["p"] for p in mine["points"]] == theirs["p"]
        assert [p["speedup"] for p in mine["points"]] == pytest.approx(theirs["speedup"])
        assert [p["lo"] for p in mine["points"]] == pytest.approx(theirs["lo"])
        assert [p["hi"] for p in mine["points"]] == pytest.approx(theirs["hi"])


def test_karp_flatt_matches_paper(gen_assets) -> None:
    for speedup, p in ((1.9, 2), (5.28, 10), (3.6, 10)):
        assert metrics.karp_flatt(speedup, p) == pytest.approx(gen_assets.karp_flatt(speedup, p))


def test_roofline_matches_paper(gen_assets) -> None:
    key = lambda r: (r["kind"], r["threads"])  # noqa: E731
    paper = {key(r): r for r in gen_assets.roofline_points()}
    ours = {key(r): r for r in metrics.hardware_limits()["roofline"]}
    assert ours.keys() == paper.keys()
    for k, r in ours.items():
        assert r["gflop_s"] == pytest.approx(paper[k]["gflop_s"])
        assert r["intensity"] == pytest.approx(paper[k]["intensity"])


def test_pipeline_speedup_matches_paper_table() -> None:
    # The same medians table_pipeline_speedup() writes into paper/tables/.
    rows = [json.loads(line) for line in
            (REPO_ROOT / "results/raw/pipeline_speedup.jsonl").read_text().splitlines() if line]
    for mode in metrics.pipeline()["modes"]:
        seq = [r for r in rows if r["mode"] == mode["mode"] and r["schedule"] == "sequential"]
        pipe = [r for r in rows if r["mode"] == mode["mode"] and r["schedule"] == "pipelined"]
        expected = st.median(r["wall_s"] for r in seq) / st.median(r["wall_s"] for r in pipe)
        assert mode["measured"] == pytest.approx(expected)
        assert mode["bound"] >= 1.0


def test_scaling_law_fit_is_well_formed() -> None:
    fit = metrics.recall_latency_throughput()["corpora"][0]["fit"]
    assert 0.0 <= fit["r2"] <= 1.0
    assert len(fit["log_s"]) == len(fit["s_over_qps_ms"])


def test_json_safe_replaces_non_finite() -> None:
    raw = {"scores": [[0.5, float("nan")], [float("inf"), -float("inf")]], "n": 2, "s": "x"}
    out = mpi_run.json_safe(raw)
    assert out == {"scores": [[0.5, None], [None, None]], "n": 2, "s": "x"}
    json.dumps(out, allow_nan=False)


def test_mpi_params_are_clamped() -> None:
    qs, shards, threads, batch = mpi_run.clean_mpi_params("a; ;b;" + "c" * 500, 99, 3, 7)
    assert qs[:2] == ["a", "b"] and len(qs[2]) == 200
    assert shards == 4 and threads == 4 and batch == 2
    with pytest.raises(ValueError):
        mpi_run.clean_mpi_params("a", "x", 1, 1)


@pytest.mark.skipif(shutil.which("mpiexec") is None, reason="needs Open MPI's mpiexec")
def test_real_mpi_run_returns_strict_json_trace() -> None:
    # Shard 2 of 3 holds fewer than m candidates for this question, so the trace has
    # padding slots: the case that once produced NaN in the response.
    out = mpi_run.run_simulation(["distributed faiss search", "-h"], 3, 1, 1)
    trace = out["trace"]
    json.dumps(trace, allow_nan=False)
    assert trace["n_ranks"] == 4
    assert [b["queries"] for b in trace["batches"]] == [["distributed faiss search"], ["-h"]]
    assert "STEP C4" in out["narration"]
