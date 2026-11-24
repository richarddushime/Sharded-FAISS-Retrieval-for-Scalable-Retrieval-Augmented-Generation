"""Reads real artifacts already on disk: results/raw/*.jsonl (benchmark rows),
results/processed/*.fit.json (scaling-law fits) and indexes/*/s*/shard_*/ (built
FAISS shards), so the dashboard's historical charts show measured numbers rather
than invented ones.

All are optional — a fresh checkout with no benchmark run yet returns empty
history and zero footprint rather than erroring.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "results"
RAW_DIR = RESULTS_DIR / "raw"
PROCESSED_DIR = RESULTS_DIR / "processed"
# docs/DATA.md names this file as the canonical shard sweep: both corpora, three
# order-alternated repetitions, one measurement method throughout.
SHARD_SWEEP_PATH = RAW_DIR / "shard_sweep_repeated.jsonl"
INDEXES_DIR = REPO_ROOT / "indexes"
DATA_DIR = REPO_ROOT / "data"


def _count_lines(path: Path) -> int:
    with path.open(encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def describe_corpora() -> list[dict[str, Any]]:
    """Corpus files under data/*.jsonl — name, doc count, and whether real
    queries/relevance judgments exist (scripts/ingest_beir.py output) vs a
    synthetic corpus (scripts/make_toy_dataset.py) — so the dashboard can
    show what data the charts below are actually measuring.
    """
    out: list[dict[str, Any]] = []
    if not DATA_DIR.exists():
        return out
    for path in sorted(DATA_DIR.glob("*.jsonl")):
        if path.name.endswith(("_queries.jsonl",)):
            continue
        base = path.stem
        try:
            n_docs = _count_lines(path)
        except OSError:
            continue
        queries_path = DATA_DIR / f"{base}_queries.jsonl"
        id_map_path = DATA_DIR / f"{base}.id_map.json"
        qrels_files = sorted(p.name for p in DATA_DIR.glob(f"{base}_qrels_*.tsv"))
        n_queries = _count_lines(queries_path) if queries_path.exists() else 0
        out.append(
            {
                "name": base,
                "docs": n_docs,
                "is_beir": id_map_path.exists(),
                "queries": n_queries,
                "qrels_files": qrels_files,
            }
        )
    return out


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Rows of one JSONL file; blank and malformed lines are skipped."""
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict):
                rows.append(row)
    return rows


def load_bench_rows() -> list[dict[str, Any]]:
    """BenchResult rows written by scripts/run_bench.py: the repeated shard sweep and any
    local single sweeps (results/raw/*_bench.jsonl), tagged with their source file.

    Other files under results/raw measure different quantities (search-only sweeps,
    MPI pipeline schedules, encoder scaling), so they are not mixed in here.
    Older rows may predate fields added later (eval_overhead_ms_avg, rtt_ms,
    per-stage *_ms_avg) — missing fields are left out rather than faked.
    """
    if not RAW_DIR.exists():
        return []
    rows: list[dict[str, Any]] = []
    for path in [SHARD_SWEEP_PATH, *sorted(RAW_DIR.glob("*_bench.jsonl"))]:
        if not path.exists():
            continue
        for row in _read_jsonl(path):
            row["_source"] = path.name
            rows.append(row)
    return rows


def load_shard_sweep() -> list[dict[str, Any]]:
    """Throughput and recall per (corpus, shard count) from the repeated shard sweep,
    with the min/max across repetitions so run-to-run noise stays visible.
    """
    if not SHARD_SWEEP_PATH.exists():
        return []
    groups: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for row in _read_jsonl(SHARD_SWEEP_PATH):
        if row.get("qps") is None or row.get("shards") is None:
            continue
        key = (str(row.get("corpus", "unknown")), int(row["shards"]))
        groups.setdefault(key, []).append(row)
    out: list[dict[str, Any]] = []
    for (corpus, shards), rows in sorted(groups.items()):
        qps = [float(r["qps"]) for r in rows]
        recalls = [float(r["mean_recall_at_k"]) for r in rows if "mean_recall_at_k" in r]
        out.append(
            {
                "corpus": corpus,
                "shards": shards,
                "qps_mean": sum(qps) / len(qps),
                "qps_min": min(qps),
                "qps_max": max(qps),
                "reps": len(rows),
                "recall_mean": sum(recalls) / len(recalls) if recalls else None,
            }
        )
    return out


def load_scaling_fit() -> dict[str, float]:
    """Most recently modified results/processed/*.fit.json, normalised to
    alpha/beta/gamma keys."""
    if not PROCESSED_DIR.exists():
        return {}
    fits = sorted(PROCESSED_DIR.glob("*.fit.json"), key=lambda p: p.stat().st_mtime)
    if not fits:
        return {}
    try:
        data = json.loads(fits[-1].read_text())
    except (json.JSONDecodeError, OSError):
        return {}
    # tolerate the older {"a": ..., "c": ...} naming from earlier script versions
    alpha = data.get("alpha", data.get("a", 0.0))
    beta = data.get("beta", 0.0)
    gamma = data.get("gamma", data.get("c", 0.0))
    return {"alpha": alpha, "beta": beta, "gamma": gamma}


def estimate_memory_footprint_mb() -> list[dict[str, Any]]:
    """Real on-disk size of each shard-count build (faiss.index + vectors.npy),
    summed across shards — a genuine proxy for per-deployment memory footprint,
    not a simulated figure.
    """
    out: list[dict[str, Any]] = []
    if not INDEXES_DIR.exists():
        return out
    for dataset_dir in sorted(p for p in INDEXES_DIR.iterdir() if p.is_dir()):
        for build_dir in sorted(dataset_dir.glob("s*")):
            if not build_dir.is_dir():
                continue
            try:
                shard_count = int(build_dir.name.lstrip("s"))
            except ValueError:
                continue
            total_bytes = 0
            n_shards_found = 0
            for shard_dir in build_dir.glob("shard_*"):
                for fname in ("faiss.index", "vectors.npy", "ids.npy"):
                    fp = shard_dir / fname
                    if fp.exists():
                        total_bytes += fp.stat().st_size
                if (shard_dir / "faiss.index").exists():
                    n_shards_found += 1
            if n_shards_found:
                out.append(
                    {
                        "dataset": dataset_dir.name,
                        "shards": shard_count,
                        "shards_on_disk": n_shards_found,
                        "total_mb": round(total_bytes / (1024 * 1024), 3),
                        "mb_per_shard": round(total_bytes / (1024 * 1024) / n_shards_found, 3),
                    }
                )
    return out


def unbuilt_index_datasets() -> list[str]:
    """Datasets with shard folders under indexes/<name>/s*/ but no faiss.index in any
    of them (e.g. only ids.npy kept), which estimate_memory_footprint_mb() leaves out.
    """
    if not INDEXES_DIR.exists():
        return []
    return [
        d.name
        for d in sorted(p for p in INDEXES_DIR.iterdir() if p.is_dir())
        if any(d.glob("s*/shard_*")) and not any(d.glob("s*/shard_*/faiss.index"))
    ]
