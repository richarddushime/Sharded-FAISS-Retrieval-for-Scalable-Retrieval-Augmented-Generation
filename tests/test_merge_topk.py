"""Stage 3 (top-k merge) correctness.

The merge is the step that makes sharding sound: if it is wrong, every recall
number in the paper is wrong for a reason that has nothing to do with ANN.
These tests pin it against an exhaustive reference.
"""
from __future__ import annotations

import numpy as np
import pytest

from sharded_faiss.merge.topk import (
    CandidateList,
    merge_topk,
    merge_topk_batch,
    parallel_merge_topk,
)


def _reference_topk(cands: list[CandidateList], k: int) -> list[int]:
    """Brute-force ground truth: sort every candidate, drop padding, take k."""
    pairs = [
        (float(s), int(i))
        for cl in cands
        for i, s in zip(cl.ids, cl.scores, strict=False)  # ragged input is a tested case
        if int(i) >= 0
    ]
    pairs.sort(reverse=True)
    return [i for _, i in pairs[:k]]


def _random_shards(n_shards: int, m: int, seed: int) -> list[CandidateList]:
    g = np.random.default_rng(seed)
    out = []
    for s in range(n_shards):
        ids = np.arange(s * m, (s + 1) * m, dtype=np.int64)
        scores = np.sort(g.random(m).astype(np.float32))[::-1].copy()
        out.append(CandidateList(ids=ids, scores=scores))
    return out


@pytest.mark.parametrize("n_shards", [1, 2, 4, 8])
@pytest.mark.parametrize("k", [1, 5, 10])
def test_merge_matches_exhaustive_reference(n_shards: int, k: int) -> None:
    cands = _random_shards(n_shards, m=20, seed=100 + n_shards)
    got = merge_topk(cands, k)
    assert [int(i) for i in got.ids] == _reference_topk(cands, k)


@pytest.mark.parametrize("threads", [2, 4, 8])
def test_parallel_merge_is_identical_to_sequential(threads: int) -> None:
    """Thread count is a performance knob, never a correctness knob."""
    cands = _random_shards(16, m=25, seed=7)
    seq = merge_topk(cands, 10)
    par = parallel_merge_topk(cands, 10, n_threads=threads)
    assert [int(i) for i in par.ids] == [int(i) for i in seq.ids]
    np.testing.assert_allclose(par.scores, seq.scores, rtol=0, atol=0)


def test_parallel_merge_falls_back_when_threads_exceed_shards() -> None:
    """len(cands) <= n_threads takes the sequential path; result must not change."""
    cands = _random_shards(3, m=10, seed=11)
    assert [int(i) for i in parallel_merge_topk(cands, 5, n_threads=8).ids] == [
        int(i) for i in merge_topk(cands, 5).ids
    ]


def test_faiss_padding_ids_are_dropped() -> None:
    """FAISS returns -1 for a slot it could not fill; -1 must never rank."""
    cands = [
        CandidateList(
            ids=np.array([3, -1, 7], dtype=np.int64),
            scores=np.array([0.9, 0.99, 0.5], dtype=np.float32),
        )
    ]
    out = merge_topk(cands, 3)
    assert -1 not in [int(i) for i in out.ids]
    assert [int(i) for i in out.ids] == [3, 7]


def test_ragged_id_score_lengths_are_truncated_not_crashed() -> None:
    cands = [
        CandidateList(
            ids=np.array([1, 2, 3], dtype=np.int64),
            scores=np.array([0.5, 0.4], dtype=np.float32),
        )
    ]
    assert [int(i) for i in merge_topk(cands, 5).ids] == [1, 2]


def test_k_larger_than_candidate_pool_returns_all() -> None:
    cands = _random_shards(2, m=3, seed=5)
    assert len(merge_topk(cands, 100).ids) == 6


@pytest.mark.parametrize("bad_k", [0, -1])
def test_non_positive_k_rejected(bad_k: int) -> None:
    with pytest.raises(ValueError):
        merge_topk(_random_shards(2, m=3, seed=1), bad_k)


def test_scores_are_returned_in_descending_order() -> None:
    out = merge_topk(_random_shards(4, m=15, seed=42), 10)
    assert list(out.scores) == sorted(out.scores, reverse=True)


@pytest.mark.parametrize("n_shards", [1, 2, 4, 8])
def test_batch_merge_matches_heap_merge(n_shards: int) -> None:
    """The vectorised batch merge used by the scaling driver must agree with merge_topk."""
    g = np.random.default_rng(n_shards)
    nq, m, k = 7, 20, 10
    per_query = [_random_shards(n_shards, m, seed=int(g.integers(1 << 30))) for _ in range(nq)]
    ids = np.stack([np.concatenate([c.ids for c in q]) for q in per_query])
    scores = np.stack([np.concatenate([c.scores for c in q]) for q in per_query])
    got_ids, got_scores = merge_topk_batch(ids, scores, k)
    for qi, cands in enumerate(per_query):
        ref = merge_topk(cands, k)
        assert [int(i) for i in got_ids[qi]] == [int(i) for i in ref.ids]
        np.testing.assert_array_equal(got_scores[qi], ref.scores)


def test_batch_merge_drops_padding_and_pads_short_rows() -> None:
    ids = np.array([[3, -1, 5], [-1, -1, 9]], dtype=np.int64)
    scores = np.array([[0.2, 0.9, 0.7], [0.5, 0.4, 0.1]], dtype=np.float32)
    got_ids, got_scores = merge_topk_batch(ids, scores, k=4)
    assert got_ids.tolist() == [[5, 3, -1, -1], [9, -1, -1, -1]]
    assert np.isneginf(got_scores[1, 1:]).all()


def test_batch_merge_breaks_ties_by_ascending_id() -> None:
    ids = np.array([[8, 2, 5]], dtype=np.int64)
    scores = np.array([[0.5, 0.5, 0.5]], dtype=np.float32)
    assert merge_topk_batch(ids, scores, k=2)[0].tolist() == [[2, 5]]
