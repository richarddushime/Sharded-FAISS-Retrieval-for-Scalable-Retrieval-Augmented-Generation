from __future__ import annotations

import numpy as np


def hash_partition(ids: np.ndarray, shard_count: int) -> np.ndarray:
    """
    Return shard_id for each id using a stable hash (here: modulo on int ids).
    """
    if shard_count <= 0:
        raise ValueError("shard_count must be > 0")
    if ids.dtype.kind not in {"i", "u"}:
        raise TypeError("ids must be integer dtype")
    return (ids % shard_count).astype(np.int32, copy=False)

