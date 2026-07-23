from __future__ import annotations

import math
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from sharded_faiss.config import IndexConfig


def _metric(cfg: IndexConfig) -> int:
    import faiss

    return faiss.METRIC_INNER_PRODUCT if cfg.metric == "ip" else faiss.METRIC_L2


def _effective_nlist(requested_nlist: int, n: int) -> int:
    """Clamp nlist to avoid degenerate IVF quantizers on small shards.

    Simply clamping nlist down to n (one point per centroid) trains a
    quantizer where every point is its own cluster, which is close to
    useless for ANN recall. FAISS's own guidance is nlist ~ 4*sqrt(n) to
    16*sqrt(n), with at least ~39 training points per centroid on average.
    We honor the smaller of: what was requested, what keeps >=39 points
    per centroid, and the sqrt(n) heuristic — and never exceed n itself.
    """
    if n <= 0:
        return requested_nlist
    by_training_density = max(1, n // 39)
    by_sqrt_heuristic = max(1, int(4 * math.sqrt(n)))
    return max(1, min(requested_nlist, n, by_training_density, by_sqrt_heuristic))


def set_faiss_threads(omp_threads: int | None) -> None:
    if omp_threads is None:
        return
    import faiss

    faiss.omp_set_num_threads(int(omp_threads))


def build_index(cfg: IndexConfig, vectors: np.ndarray, ids: np.ndarray | None = None):
    import faiss

    set_faiss_threads(cfg.omp_threads)
    d = int(cfg.dim)
    if vectors.ndim != 2 or vectors.shape[1] != d:
        raise ValueError(f"vectors must be (n, {d}) got {vectors.shape}")
    vectors = np.asarray(vectors, dtype=np.float32)
    n = int(vectors.shape[0])
    if ids is not None:
        ids = np.asarray(ids, dtype=np.int64)
        if ids.shape != (n,):
            raise ValueError(f"ids must be shape ({n},) got {ids.shape}")

    m = _metric(cfg)
    if cfg.kind == "flat":
        index = faiss.IndexFlat(d, m)
    elif cfg.kind == "ivf_flat":
        nlist = _effective_nlist(int(cfg.nlist), n)
        quantizer = faiss.IndexFlat(d, m)
        index = faiss.IndexIVFFlat(quantizer, d, nlist, m)
        if n > 0:
            index.train(vectors)
    elif cfg.kind == "hnsw_flat":
        index = faiss.IndexHNSWFlat(d, int(cfg.hnsw_m), m)
    elif cfg.kind == "ivf_pq":
        nlist = _effective_nlist(int(cfg.nlist), n)
        quantizer = faiss.IndexFlat(d, m)
        index = faiss.IndexIVFPQ(
            quantizer, d, nlist, int(cfg.pq_m), int(cfg.pq_nbits), m
        )
        if n > 0:
            index.train(vectors)
    else:
        raise ValueError(f"Unknown index kind {cfg.kind}")

    if hasattr(index, "nprobe") and cfg.kind.startswith("ivf"):
        index.nprobe = int(cfg.nprobe)

    if ids is None:
        index.add(vectors)
        return index

    id_index = faiss.IndexIDMap2(index)
    id_index.add_with_ids(vectors, ids)
    return id_index


def save_index(index, out_path: Path, cfg: IndexConfig) -> None:
    import faiss

    out_path.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(out_path))
    (out_path.parent / "index_config.json").write_text(
        __import__("json").dumps(asdict(cfg), indent=2), encoding="utf-8"
    )


def load_index(index_path: Path):
    import faiss

    return faiss.read_index(str(index_path))


def index_info(index) -> dict[str, Any]:
    info: dict[str, Any] = {"ntotal": int(index.ntotal)}
    if hasattr(index, "d"):
        info["dim"] = int(index.d)
    if hasattr(index, "nprobe"):
        info["nprobe"] = int(index.nprobe)
    return info

