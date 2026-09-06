"""FAISS index construction and search wrappers."""
from __future__ import annotations

import json

import numpy as np
import pytest
from conftest import unit_vectors  # noqa: E402  (tests/ is on sys.path under pytest)

from sharded_faiss.config import IndexConfig
from sharded_faiss.index.faiss_factory import (
    _effective_nlist,
    build_index,
    index_info,
    load_index,
    save_index,
)
from sharded_faiss.index.search import batch_search_topk, search_topk

faiss = pytest.importorskip("faiss", reason="faiss-cpu not installed")

DIM = 32


def _cfg(**kw) -> IndexConfig:
    return IndexConfig(dim=DIM, metric="ip", **kw)


def test_effective_nlist_never_exceeds_corpus_size() -> None:
    assert _effective_nlist(4096, 100) <= 100


def test_effective_nlist_keeps_centroids_trainable() -> None:
    """A quantizer with ~1 point per centroid trains but is useless; the clamp
    must keep roughly >=39 training points per centroid."""
    n = 780
    assert _effective_nlist(4096, n) <= max(1, n // 39)


def test_effective_nlist_honours_a_small_request() -> None:
    assert _effective_nlist(8, 100_000) == 8


def test_flat_index_is_exact(corpus_vectors, query_vectors) -> None:
    """IndexFlat must agree with brute-force numpy — this is the ground truth
    every recall number in the paper is measured against."""
    idx = build_index(_cfg(kind="flat"), corpus_vectors)
    got = batch_search_topk(idx, query_vectors, 5)
    expected = np.argsort(-(query_vectors @ corpus_vectors.T), axis=1)[:, :5]
    np.testing.assert_array_equal(got.ids, expected)


def test_search_topk_matches_batch_search_for_one_query(corpus_vectors, query_vectors) -> None:
    idx = build_index(_cfg(kind="flat"), corpus_vectors)
    single = search_topk(idx, query_vectors[0], 5)
    batched = batch_search_topk(idx, query_vectors, 5).result_for(0)
    np.testing.assert_array_equal(single.ids, batched.ids)


def test_batch_search_accepts_a_single_1d_query(corpus_vectors, query_vectors) -> None:
    idx = build_index(_cfg(kind="flat"), corpus_vectors)
    assert batch_search_topk(idx, query_vectors[0], 3).nq == 1


def test_search_topk_rejects_a_matrix(corpus_vectors, query_vectors) -> None:
    idx = build_index(_cfg(kind="flat"), corpus_vectors)
    with pytest.raises(ValueError):
        search_topk(idx, query_vectors, 3)


@pytest.mark.parametrize("kind", ["flat", "ivf_flat", "hnsw_flat"])
def test_every_index_kind_builds_and_returns_valid_ids(kind, corpus_vectors, query_vectors) -> None:
    idx = build_index(_cfg(kind=kind, nlist=32, nprobe=8), corpus_vectors)
    assert idx.ntotal == corpus_vectors.shape[0]
    ids = batch_search_topk(idx, query_vectors, 5).ids
    assert ((ids >= 0) & (ids < corpus_vectors.shape[0])).all()


def test_explicit_ids_survive_search(corpus_vectors, query_vectors) -> None:
    """Sharded search returns global doc ids, not shard-local row offsets — the
    IndexIDMap2 wrapper is what makes the merged top-k addressable."""
    ext = np.arange(1000, 1000 + corpus_vectors.shape[0], dtype=np.int64)
    idx = build_index(_cfg(kind="flat"), corpus_vectors, ids=ext)
    got = batch_search_topk(idx, query_vectors, 5).ids
    assert (got >= 1000).all()


def test_dimension_mismatch_is_rejected() -> None:
    with pytest.raises(ValueError):
        build_index(_cfg(kind="flat"), unit_vectors(10, DIM + 1, seed=9))


def test_id_length_mismatch_is_rejected(corpus_vectors) -> None:
    with pytest.raises(ValueError):
        build_index(_cfg(kind="flat"), corpus_vectors, ids=np.arange(3, dtype=np.int64))


def test_save_load_roundtrip_preserves_results(tmp_path, corpus_vectors, query_vectors) -> None:
    cfg = _cfg(kind="ivf_flat", nlist=16, nprobe=8)
    idx = build_index(cfg, corpus_vectors)
    before = batch_search_topk(idx, query_vectors, 5).ids

    out = tmp_path / "shard" / "index.faiss"
    save_index(idx, out, cfg)
    after = batch_search_topk(load_index(out), query_vectors, 5).ids

    np.testing.assert_array_equal(before, after)
    # The sidecar config is what makes a persisted shard self-describing.
    sidecar = json.loads((out.parent / "index_config.json").read_text())
    assert sidecar["kind"] == "ivf_flat" and sidecar["dim"] == DIM


def test_index_info_reports_size_and_dim(corpus_vectors) -> None:
    info = index_info(build_index(_cfg(kind="flat"), corpus_vectors))
    assert info["ntotal"] == corpus_vectors.shape[0] and info["dim"] == DIM
