"""The artifact's central correctness claim, in executable form.

Claim C1: partitioning a corpus across S shards, searching each shard for its
local top-M, and merging changes *nothing* about the answer — provided the
per-shard index is exact and M >= k. Any recall shortfall reported in the paper
is therefore attributable to ANN approximation or a straggler timeout, never to
the sharding scheme itself.

Run against exact (Flat) shards so the claim is testable as strict equality
rather than a tolerance. The approximate-index case is measured, not asserted:
see experiments/E01_correctness.yaml.
"""
from __future__ import annotations

import numpy as np
import pytest
from conftest import unit_vectors  # noqa: E402

from sharded_faiss.config import IndexConfig
from sharded_faiss.index.faiss_factory import build_index
from sharded_faiss.index.search import batch_search_topk
from sharded_faiss.merge.topk import CandidateList, merge_topk, parallel_merge_topk
from sharded_faiss.shard.partition import hash_partition
from sharded_faiss.shard.storage import ShardStore

pytest.importorskip("faiss", reason="faiss-cpu not installed")

DIM = 32
N_DOCS = 400
K = 10


def _sharded_search(vectors, ids, queries, shards, k, m, merge_threads=1):
    """Build S disjoint shards, search each, merge — the pipeline minus MPI."""
    assignment = hash_partition(ids, shards)
    indexes = []
    for s in range(shards):
        mask = assignment == s
        indexes.append(build_index(IndexConfig(kind="flat", dim=DIM, metric="ip"),
                                   vectors[mask], ids=ids[mask]))

    out = []
    per_shard = [batch_search_topk(idx, queries, m) for idx in indexes]
    for qi in range(queries.shape[0]):
        cands = [
            CandidateList(ids=r.ids[qi], scores=r.scores[qi])
            for r in per_shard
        ]
        merged = (
            parallel_merge_topk(cands, k, n_threads=merge_threads)
            if merge_threads > 1
            else merge_topk(cands, k)
        )
        out.append([int(i) for i in merged.ids])
    return out


@pytest.fixture(scope="module")
def corpus():
    vectors = unit_vectors(N_DOCS, DIM, seed=31)
    ids = np.arange(N_DOCS, dtype=np.int64)
    queries = unit_vectors(24, DIM, seed=32)
    return vectors, ids, queries


@pytest.fixture(scope="module")
def exhaustive(corpus):
    """Single unsharded exact index — the baseline the shards must reproduce."""
    vectors, ids, queries = corpus
    idx = build_index(IndexConfig(kind="flat", dim=DIM, metric="ip"), vectors, ids=ids)
    return [[int(i) for i in row] for row in batch_search_topk(idx, queries, K).ids]


@pytest.mark.parametrize("shards", [1, 2, 4, 8])
def test_sharded_topk_is_identical_to_unsharded(corpus, exhaustive, shards) -> None:
    vectors, ids, queries = corpus
    assert _sharded_search(vectors, ids, queries, shards, K, m=50) == exhaustive


@pytest.mark.parametrize("merge_threads", [2, 4])
def test_result_is_independent_of_merge_thread_count(corpus, exhaustive, merge_threads) -> None:
    vectors, ids, queries = corpus
    got = _sharded_search(vectors, ids, queries, 8, K, m=50, merge_threads=merge_threads)
    assert got == exhaustive


def test_local_top_m_equal_to_k_is_still_exact(corpus, exhaustive) -> None:
    """M == k is the tightest setting that remains provably lossless: each shard
    can contribute at most k of the global k."""
    vectors, ids, queries = corpus
    assert _sharded_search(vectors, ids, queries, 4, K, m=K) == exhaustive


def test_shard_store_roundtrip_preserves_vectors(tmp_path) -> None:
    """Shard payloads are written once at build time and re-read by every rank;
    a lossy roundtrip would desynchronise ranks from the ids they report."""
    ids = np.arange(50, dtype=np.int64)
    vecs = unit_vectors(50, DIM, seed=44)
    store = ShardStore(tmp_path / "s0")
    store.write(ids, vecs, [{"id": int(i), "text": f"doc {i}"} for i in ids])

    got_ids, got_vecs = store.load_ids_vectors()
    np.testing.assert_array_equal(got_ids, ids)
    np.testing.assert_allclose(got_vecs, vecs)
    assert store.meta_path.read_text().count("\n") == 50
