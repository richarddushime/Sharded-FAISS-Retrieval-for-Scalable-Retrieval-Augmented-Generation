"""
FAISS search helpers.

search_topk:       single-vector query  — used per-query in coordinator logic
batch_search_topk: matrix query (nq, d) — FAISS calls its internal OpenMP
                   parallelism across the nq queries; shard ranks call this
                   to exploit intra-node thread parallelism during Stage 2.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SearchResult:
    ids: np.ndarray     # (k,) int64
    scores: np.ndarray  # (k,) float32


@dataclass(frozen=True)
class BatchSearchResult:
    ids: np.ndarray     # (nq, k) int64
    scores: np.ndarray  # (nq, k) float32
    nq: int

    def result_for(self, qi: int) -> SearchResult:
        return SearchResult(
            ids=self.ids[qi].astype(np.int64, copy=False),
            scores=self.scores[qi].astype(np.float32, copy=False),
        )


def search_topk(index, query_vec: np.ndarray, top_k: int) -> SearchResult:
    q = np.asarray(query_vec, dtype=np.float32)
    if q.ndim == 1:
        q = q[None, :]
    if q.shape[0] != 1:
        raise ValueError("query_vec must be a single vector")
    scores, ids = index.search(q, int(top_k))
    return SearchResult(
        ids=ids[0].astype(np.int64, copy=False),
        scores=scores[0].astype(np.float32, copy=False),
    )


def batch_search_topk(index, query_matrix: np.ndarray, top_k: int) -> BatchSearchResult:
    """
    Search index for a batch of queries simultaneously.

    FAISS's index.search() on a 2-D matrix uses its internal OpenMP parallel
    regions to process multiple queries in parallel — this is intra-node
    (thread-level) data parallelism within a single shard rank.

    Args:
        index:        FAISS index (any family — Flat, IVF, HNSW, PQ)
        query_matrix: (nq, d) float32 query embeddings
        top_k:        number of neighbours per query

    Returns:
        BatchSearchResult with ids (nq, top_k) and scores (nq, top_k)
    """
    q = np.asarray(query_matrix, dtype=np.float32)
    if q.ndim == 1:
        q = q[None, :]
    if q.ndim != 2:
        raise ValueError("query_matrix must be 1-D or 2-D")
    nq = q.shape[0]
    scores, ids = index.search(q, int(top_k))
    return BatchSearchResult(
        ids=ids.astype(np.int64, copy=False),
        scores=scores.astype(np.float32, copy=False),
        nq=nq,
    )
