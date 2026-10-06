"""Configuration objects for the index, the shard build and the query pipeline.

PipelineConfig defines the four-stage task-parallel pipeline that the online query
path implements; the stage numbering used throughout this package and in the report
is fixed here.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

IndexKind = Literal["flat", "ivf_flat", "hnsw_flat", "ivf_pq"]


@dataclass(frozen=True)
class IndexConfig:
    kind: IndexKind = "ivf_flat"
    dim: int = 384
    metric: Literal["ip", "l2"] = "ip"
    nlist: int = 4096
    nprobe: int = 16
    hnsw_m: int = 32
    pq_m: int = 32      # number of subquantizers (ivf_pq)
    pq_nbits: int = 8
    omp_threads: int | None = None  # None = let FAISS decide


@dataclass(frozen=True)
class ShardConfig:
    shard_id: int
    shard_count: int


@dataclass(frozen=True)
class BuildConfig:
    input_jsonl: Path
    output_dir: Path
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    batch_size: int = 64
    shard_count: int = 1
    index: IndexConfig = field(default_factory=IndexConfig)
    seed: int = 123
    parallel_build: bool = True  # build shard indexes in parallel (data parallelism)


@dataclass(frozen=True)
class PipelineConfig:
    """
    Controls the 4-stage task-parallel query pipeline.

      Stage 1 — Encode:  transformer neural-net inference (Thread-1)
      Stage 2 — Search:  FAISS ANN per shard (Thread-2; MPI + FAISS OpenMP)
      Stage 3 — Merge:   heap sort over shard candidate lists (Thread-3, parallel_merge_topk)
      Stage 4 — Rerank:  BM25 lexical scoring (Thread-3, same thread as merge)

    The pipeline overlaps stages across successive query micro-batches:
      enc(B_{i+1}) ∥ search(B_i)   → encode overlaps with shard ANN search
      merge(B_i)   ∥ search(B_{i+1}) → merge overlaps with next round of search
    """
    mpi_batch_size: int = 16       # queries per MPI bcast/gather round
    merge_threads: int = 4         # threads for parallel_merge_topk
    use_rerank: bool = True        # enable BM25 Stage 4
    timeout_s: float = 0.0         # 0 = wait-all; >0 = straggler cutoff
    encode_queue_depth: int = 3    # pre-encoded batches to buffer
    result_queue_depth: int = 3    # gathered results to buffer before merge


@dataclass(frozen=True)
class QueryConfig:
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    top_k: int = 10
    local_top_m: int = 50
    pipeline: PipelineConfig = field(default_factory=PipelineConfig)


@dataclass(frozen=True)
class PathsConfig:
    index_dir: Path
