"""
Top-k merge — Stage 3 of the task-parallel query pipeline.

merge_topk:          sequential heap merge,   O(S·M log k)
parallel_merge_topk: multi-threaded heap merge, O((S/T)·M log k + T log k)
                     uses a ThreadPoolExecutor (OpenMP-style intra-node threads)
                     so this stage itself is both algorithmically distinct from
                     ANN search (Stage 2) *and* internally thread-parallel.
merge_topk_batch:    vectorised merge of a whole micro-batch at once; the heap
                     merges run once per query in the interpreter, which makes
                     the coordinator a serial bottleneck once search is parallel.
"""
from __future__ import annotations

import heapq
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CandidateList:
    ids: np.ndarray    # (m,) int64
    scores: np.ndarray  # (m,) float32


def merge_topk(cands: list[CandidateList], k: int) -> CandidateList:
    """Merge shard-local ranked lists into a global top-k (higher score = better)."""
    if k <= 0:
        raise ValueError("k must be > 0")
    heap: list[tuple[float, int]] = []
    for cl in cands:
        ids = np.asarray(cl.ids, dtype=np.int64)
        scores = np.asarray(cl.scores, dtype=np.float32)
        n = min(len(ids), len(scores))
        for j in range(n):
            s = float(scores[j])
            did = int(ids[j])
            if did < 0:
                continue
            if len(heap) < k:
                heapq.heappush(heap, (s, did))
            elif s > heap[0][0]:
                heapq.heapreplace(heap, (s, did))

    heap.sort(reverse=True)
    out_scores = np.array([h[0] for h in heap], dtype=np.float32)
    out_ids = np.array([h[1] for h in heap], dtype=np.int64)
    return CandidateList(ids=out_ids, scores=out_scores)


def parallel_merge_topk(
    cands: list[CandidateList],
    k: int,
    n_threads: int = 1,
) -> CandidateList:
    """
    Two-level parallel top-k merge using n_threads worker threads.

    Phase 1: n_threads threads each merge a disjoint chunk of shard candidate
             lists into a local top-k (thread-level intra-node parallelism).
    Phase 2: a single sequential merge of the n_threads partial results.

    Complexity: O((S/T)·M log k) parallel + O(T log k) sequential,
    vs O(S·M log k) for sequential merge_topk.

    Falls back to sequential when n_threads <= 1 or len(cands) <= n_threads.
    """
    if n_threads <= 1 or len(cands) <= n_threads:
        return merge_topk(cands, k)

    chunk_size = max(1, (len(cands) + n_threads - 1) // n_threads)
    chunks = [cands[i : i + chunk_size] for i in range(0, len(cands), chunk_size)]

    with ThreadPoolExecutor(max_workers=len(chunks)) as ex:
        sub_results: list[CandidateList] = list(
            ex.map(lambda c: merge_topk(c, k), chunks)
        )

    return merge_topk(sub_results, k)


def merge_topk_batch(
    ids: np.ndarray, scores: np.ndarray, k: int
) -> tuple[np.ndarray, np.ndarray]:
    """Global top-k for every query of a batch from concatenated shard results.

    Args:
        ids, scores: (nq, S*M) arrays, the S shard-local top-M lists of each query
                     laid side by side; id -1 marks FAISS padding.
        k:           results to keep per query.

    Returns:
        (ids, scores), each (nq, k), ordered by descending score with ties broken
        by ascending id. Rows with fewer than k valid candidates are padded with
        id -1 and score -inf.
    """
    if k <= 0:
        raise ValueError("k must be > 0")
    ids = np.asarray(ids, dtype=np.int64)
    scores = np.where(ids < 0, -np.inf, np.asarray(scores, dtype=np.float32))
    width = scores.shape[1]
    order = np.lexsort((ids, -scores), axis=1)[:, :k]
    out_ids = np.take_along_axis(ids, order, axis=1)
    out_scores = np.take_along_axis(scores, order, axis=1)
    out_ids = np.where(np.isfinite(out_scores), out_ids, -1)
    if width < k:
        pad = k - width
        out_ids = np.pad(out_ids, ((0, 0), (0, pad)), constant_values=-1)
        out_scores = np.pad(out_scores, ((0, 0), (0, pad)), constant_values=-np.inf)
    return out_ids, out_scores.astype(np.float32)
