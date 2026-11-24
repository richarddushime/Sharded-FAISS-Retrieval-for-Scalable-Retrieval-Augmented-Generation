"""
fit_shard_sweep.py — fit the scaling law to the repeated shard sweep.

Fits S/QPS ≈ alpha*ln(S) + beta*RTT + gamma with run_bench.fit_scaling_law to the
median QPS of each (corpus, shard count) in results/raw/shard_sweep_repeated.jsonl,
and writes one results/processed/shard_sweep_repeated_<corpus>.fit.json per corpus.

    python scripts/fit_shard_sweep.py

Medians, not every run: the sweep repeats each configuration, and one trec-covid
S=1 run is 2.2x slower than the other two (an efficiency-core placement), which a
mean or a fit over all runs would carry into the coefficients.
"""
from __future__ import annotations

import json
import statistics
from collections import defaultdict
from dataclasses import fields, replace
from pathlib import Path

import numpy as np
from run_bench import BenchResult, fit_scaling_law

ROOT = Path(__file__).resolve().parents[1]
SWEEP = ROOT / "results" / "raw" / "shard_sweep_repeated.jsonl"
PROCESSED = ROOT / "results" / "processed"
_BENCH_FIELDS = {f.name for f in fields(BenchResult)}


def median_points(sweep: Path = SWEEP) -> dict[str, list[BenchResult]]:
    """One BenchResult per (corpus, shard count) whose qps is the median over its runs."""
    groups: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for line in sweep.read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            groups[(row["corpus"], row["shards"])].append(row)

    points: dict[str, list[BenchResult]] = defaultdict(list)
    for (corpus, _), runs in sorted(groups.items()):
        if len({r["rtt_ms"] for r in runs}) != 1:
            raise ValueError(f"{corpus}: runs of one shard count span several RTT conditions")
        base = BenchResult(**{k: v for k, v in runs[0].items() if k in _BENCH_FIELDS})
        points[corpus].append(replace(base, qps=statistics.median(r["qps"] for r in runs)))
    return dict(points)


def r_squared(points: list[BenchResult], fit: dict[str, float]) -> float:
    s = np.array([p.shards for p in points], dtype=np.float64)
    y = s / np.array([p.qps for p in points])
    rtt = np.array([p.rtt_ms for p in points], dtype=np.float64)
    pred = fit["alpha"] * np.log(s) + fit["beta"] * rtt + fit["gamma"]
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return 1.0 - float(np.sum((y - pred) ** 2)) / ss_tot if ss_tot else 1.0


def fit_corpora(sweep: Path = SWEEP) -> dict[str, dict]:
    """Per corpus: fit_scaling_law's alpha/beta/gamma plus the data and provenance behind it."""
    out = {}
    for corpus, points in median_points(sweep).items():
        fit = fit_scaling_law(points)
        out[corpus] = {
            **fit,
            "r2": r_squared(points, fit),
            "corpus": corpus,
            "units": "seconds (S/QPS in s, natural log)",
            "source": str(sweep.relative_to(ROOT)),
            "aggregate": "median QPS over the runs of each shard count",
            "shards": [p.shards for p in points],
            "qps_median": [p.qps for p in points],
            "rtt_ms": sorted({p.rtt_ms for p in points}),
        }
    return out


def main() -> None:
    PROCESSED.mkdir(parents=True, exist_ok=True)
    for corpus, fit in fit_corpora().items():
        path = PROCESSED / f"shard_sweep_repeated_{corpus}.fit.json"
        path.write_text(json.dumps(fit, indent=2) + "\n", encoding="utf-8")
        print(f"{corpus:>10}: alpha={fit['alpha'] * 1e3:.4f} ms  beta={fit['beta']:.4f}  "
              f"gamma={fit['gamma'] * 1e3:.4f} ms  R²={fit['r2']:.3f}  -> {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
