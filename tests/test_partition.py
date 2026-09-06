"""Shard assignment: determinism and balance.

Recall of the sharded system is only comparable to the single-index baseline if
partitioning is a pure function of the doc id — a partition that drifts between
the build run and the eval run silently changes what "the same corpus" means.
"""
from __future__ import annotations

import numpy as np
import pytest

from sharded_faiss.shard.partition import hash_partition


@pytest.mark.parametrize("shards", [1, 2, 4, 8, 16])
def test_every_id_lands_in_range(shards: int) -> None:
    ids = np.arange(1000, dtype=np.int64)
    assigned = hash_partition(ids, shards)
    assert assigned.min() >= 0 and assigned.max() < shards
    assert assigned.shape == ids.shape


def test_partition_is_deterministic_across_calls() -> None:
    ids = np.random.default_rng(3).integers(0, 10**6, size=500).astype(np.int64)
    np.testing.assert_array_equal(hash_partition(ids, 4), hash_partition(ids, 4))


def test_contiguous_ids_are_balanced() -> None:
    """Modulo on dense ids gives exact balance; unbalanced shards would skew
    per-shard latency and make the scaling curve meaningless."""
    counts = np.bincount(hash_partition(np.arange(1024, dtype=np.int64), 4), minlength=4)
    assert set(counts.tolist()) == {256}


def test_partition_is_a_disjoint_cover() -> None:
    ids = np.arange(300, dtype=np.int64)
    assigned = hash_partition(ids, 7)
    recovered = np.sort(np.concatenate([ids[assigned == s] for s in range(7)]))
    np.testing.assert_array_equal(recovered, ids)


@pytest.mark.parametrize("bad", [0, -3])
def test_non_positive_shard_count_rejected(bad: int) -> None:
    with pytest.raises(ValueError):
        hash_partition(np.arange(10, dtype=np.int64), bad)


def test_float_ids_rejected() -> None:
    with pytest.raises(TypeError):
        hash_partition(np.arange(10, dtype=np.float32), 4)
