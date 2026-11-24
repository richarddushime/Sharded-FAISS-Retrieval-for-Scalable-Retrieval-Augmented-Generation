"""Guards on the committed evidence in results/.

An artifact's credibility rests on the claim that the numbers in the paper came
out of the code in the repository. These tests make that checkable rather than
asserted: the committed derived values must still be reproducible from the
committed raw values, and every raw row must carry the metadata needed to say
what condition it was measured under.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW = REPO_ROOT / "results" / "raw"
PROCESSED = REPO_ROOT / "results" / "processed"

# Single sweeps written by run_bench.py (`make full`); none is committed, so the tests over
# them only run after a local full-tier run. The repeated sweep is the committed evidence.
SWEEPS = sorted(RAW.glob("*_bench.jsonl"))
REPEATED_SWEEP = RAW / "shard_sweep_repeated.jsonl"
ROW_FILES = [*SWEEPS, REPEATED_SWEEP]

# Fields without which a row cannot be interpreted or replotted later.
REQUIRED_FIELDS = {
    "mode", "shards", "queries", "k", "m", "merge_threads", "use_rerank",
    "mean_recall_at_k", "p50_ms", "p95_ms", "p99_ms", "qps", "rtt_ms",
}


def _rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def test_shard_sweep_is_committed() -> None:
    """A research artifact with no committed measurements has nothing to verify."""
    assert REPEATED_SWEEP.exists(), f"{REPEATED_SWEEP.relative_to(REPO_ROOT)} is not committed"


@pytest.mark.parametrize("path", ROW_FILES, ids=lambda p: p.name)
def test_every_row_is_self_describing(path: Path) -> None:
    for i, row in enumerate(_rows(path)):
        missing = REQUIRED_FIELDS - row.keys()
        assert not missing, f"{path.name} row {i} missing {sorted(missing)}"


@pytest.mark.parametrize("path", ROW_FILES, ids=lambda p: p.name)
def test_recorded_values_are_physically_plausible(path: Path) -> None:
    for row in _rows(path):
        assert 0.0 <= row["mean_recall_at_k"] <= 1.0
        assert row["qps"] > 0 and row["shards"] >= 1
        # Percentiles must be ordered, or the tail-latency discussion is meaningless.
        assert row["p50_ms"] <= row["p95_ms"] <= row["p99_ms"]


@pytest.mark.parametrize("path", SWEEPS, ids=lambda p: p.name)
def test_shard_counts_are_unique_within_a_sweep(path: Path) -> None:
    """Duplicate shard counts mean two runs were concatenated into one sweep;
    a fit over the sweep would then silently weight that configuration twice."""
    shards = [r["shards"] for r in _rows(path)]
    assert len(shards) == len(set(shards))


REPEATED_FITS = sorted(PROCESSED.glob("shard_sweep_repeated_*.fit.json"))


def test_repeated_sweep_fits_are_committed() -> None:
    assert REPEATED_FITS, "no results/processed/shard_sweep_repeated_*.fit.json; run scripts/fit_shard_sweep.py"


@pytest.mark.parametrize("fit_path", REPEATED_FITS, ids=lambda p: p.name)
def test_repeated_sweep_fit_still_reproduces_from_raw(fit_path: Path) -> None:
    """Same guarantee as test_committed_fit_still_reproduces_from_raw, for the fits to
    the medians of the repeated shard sweep."""
    from fit_shard_sweep import fit_corpora

    committed = json.loads(fit_path.read_text())
    recomputed = fit_corpora()[committed["corpus"]]
    for key in ("alpha", "beta", "gamma", "r2"):
        assert recomputed[key] == pytest.approx(committed[key], rel=1e-9), (
            f"{key} drifted: committed {committed[key]}, recomputed {recomputed[key]}"
        )
    assert recomputed["qps_median"] == pytest.approx(committed["qps_median"], rel=1e-12)


def test_figure_manifest_matches_the_results_it_cites() -> None:
    """The figures in the paper are generated from results/ at build time; this
    asserts the committed manifest was generated from the *current* results and
    not from an earlier revision of them."""
    import hashlib

    manifest_path = REPO_ROOT / "paper" / "figures" / "figures.manifest.json"
    if not manifest_path.exists():
        pytest.skip("figures not generated yet; run 'make figures'")

    manifest = json.loads(manifest_path.read_text())
    assets = {**manifest["figures"], **manifest.get("tables", {})}
    for name, entry in assets.items():
        # Single-source assets record source/source_sha256; assets built from
        # several result files record a sources mapping of path -> sha256.
        sources = entry.get("sources") or {entry["source"]: entry["source_sha256"]}
        for rel, expected in sources.items():
            source = REPO_ROOT / rel
            assert source.exists(), f"{name} cites a missing source: {rel}"
            digest = hashlib.sha256(source.read_bytes()).hexdigest()
            assert digest == expected, (
                f"{name} was generated from an older {rel}; run 'make figures'"
            )
