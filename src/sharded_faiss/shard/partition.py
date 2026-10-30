from __future__ import annotations

import numpy as np


def hash_partition(ids: np.ndarray, shard_count: int) -> np.ndarray:
    """Shard of each document id, ``id mod shard_count``.

    A pure function of the id, so a sharded build stays comparable with the unsharded
    baseline across runs and machines, and contiguous ids give shards that differ in
    size by at most one.
    """
    if shard_count <= 0:
        raise ValueError("shard_count must be > 0")
    if ids.dtype.kind not in {"i", "u"}:
        raise TypeError("ids must be integer dtype")
    return (ids % shard_count).astype(np.int32, copy=False)

