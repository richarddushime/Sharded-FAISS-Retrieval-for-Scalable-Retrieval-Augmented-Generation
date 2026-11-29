# Implementation

How the code works. Measured results are in `paper/main.tex`; claims and limitations in
[ARTIFACT.md](../ARTIFACT.md); data and result files in [DATA.md](DATA.md).

## Parallelism

| Level | Kind | What runs in parallel | Where |
|---|---|---|---|
| 1 | Task ∥ | Encode, search, merge+rerank on different micro-batches | Coordinator threads + bounded queues, `scripts/run_bench_mpi.py` |
| 2 | Data ∥, inter-process | The same search on disjoint corpus partitions (and centroid slices in the scaling kernel) | MPI ranks |
| 3 | Data ∥, intra-process | The `nq` queries of a micro-batch | FAISS OpenMP threads in each rank |
| – | Device ∥ | Transformer encoder on the Apple GPU (MPS) | Stage 1 |
| – | Data ∥, offline | The same index build per shard | `ThreadPoolExecutor` in `scripts/build_index.py` |

Data parallelism runs the same routine on different data; task parallelism runs different
algorithms at the same time on different micro-batches. Levels 2 and 3 multiply:
`r` ranks × `t` threads = `p` processing elements.

**OpenMP inside FAISS.** For a batch of `nq` queries, IVF search splits the queries into `t`
contiguous blocks, one per thread, each with a private heap over the shared index. A
single-query call leaves the threads idle, which is why shard ranks always search a whole
micro-batch (`batch_search_topk`).

**Python threads on the coordinator.** The stage threads share the GIL. Torch, FAISS and
blocking MPI calls release it; BM25, the heap merge and pickling hold it. Only the main thread
calls MPI.

**Two OpenMP runtimes.** torch and the faiss-cpu wheel each bundle `libomp`; a process that
loads both crashes or livelocks with more than one OpenMP thread ([failures.md](failures.md)
F2, F4). Processes that encode therefore run FAISS single-threaded; multi-threaded FAISS runs
only in shard ranks and the scaling kernel, which never load torch.

### The four stages

| Stage | Algorithm | Data structures | Entry point |
|---|---|---|---|
| 1 Encode | Transformer forward pass, mean pooling, L2 normalisation | Dense float32 matrices | `Encoder.encode_texts()` |
| 2 Search | IVF probe + scan (or HNSW traversal) | Inverted lists / graph | `batch_search_topk()` |
| 3 Merge | Bounded min-heap over ranked lists | Binary heap | `parallel_merge_topk()` |
| 4 Rerank | BM25 over token bags | Sparse counters, IDF dict | `BM25Index.rerank()` |

Stages 3 and 4 run on the same thread, so the pipeline is four-stage in decomposition and
three-way concurrent at steady state:

```
Thread-1 (Enc):    [enc B0]          [enc B1]          [enc B2]
Thread-2 (MPI):            [bcast0][gather0][bcast1][gather1][bcast2]
Thread-3 (Merge):                           [merge+rerank B0] [merge+rerank B1]
Shard ranks:                       [srch B0 (OMP)]  [srch B1 (OMP)]
```

A batch completes once per slowest-stage time, so the speedup over `--schedule sequential` is
at most Σ stage / max stage.

## Code map

`src/sharded_faiss/`:

| Module | Contents |
|---|---|
| `config.py` | Frozen dataclasses: `IndexConfig` (kind, dim 384, nlist 4096, nprobe 16, …), `BuildConfig`, `PipelineConfig` (micro-batch 16, merge threads 4, queue depths 3, timeout), `QueryConfig` (k 10, M 50) |
| `embed/encoder.py` | `Encoder`: lazy-loading `all-MiniLM-L6-v2` wrapper, normalised embeddings. Callers that time encoding encode one batch first, so the model load stays out of the timer |
| `shard/partition.py` | `hash_partition`: shard = `id mod S`, a pure function of the id |
| `shard/storage.py` | `ShardStore`: per-shard `vectors.npy`, `ids.npy`, `meta.jsonl` (plus `faiss.index`, `index_config.json` written by the build) |
| `index/faiss_factory.py` | `build_index` for `flat`, `ivf_flat`, `hnsw_flat`, `ivf_pq`, always wrapped in `IndexIDMap2` when ids are given (the build always gives them), so searches return global document ids. `_effective_nlist` clamps `nlist` to min(requested, n // 39, 4√n, n), keeping ≥ 39 training points per centroid |
| `index/search.py` | `batch_search_topk`: one FAISS call for an `(nq, d)` matrix |
| `merge/topk.py` | `merge_topk` (size-k heap, O(S·M log k)); `parallel_merge_topk` (T chunks then one final merge; falls back to `merge_topk` when S ≤ T; threads interleave under the GIL); `merge_topk_batch` (one vectorised sort per batch, used by the scaling kernel) |
| `rerank/bm25.py` | `BM25Index`: `\w+` lower-case tokens, Lucene IDF, k1 = 1.5, b = 0.75. Reorders the merged top-k; its index holds the whole corpus on the coordinator |
| `distributed/mpi_topology.py` | `MpiTopology`: rank 0 = coordinator, rank s+1 = shard s; rejects a launch where `size != S + 1` |
| `observability/metrics.py` | `StageTimes` (encode, fanout, search, gather, merge, rerank) and `PipelineStats`. Its `overlap_savings_s` and `pipeline_speedup` (Σ stages / wall) show overlap but overstate the gain; speedup is reported only as `T_seq / T_pipe` |

`scripts/` (benchmark drivers and tools; `make help` lists the wrappers):

| Script | Purpose |
|---|---|
| `ingest_beir.py` | BEIR dataset → `{id, text}` JSONL, queries, qrels and an id map |
| `build_index.py`, `build_indexes_sweep.py` | Embed, partition, build S shard indexes in parallel; several S in one pass |
| `run_bench_mpi.py` | The serving pipeline, standalone (threads) or under `mpirun`; `--schedule sequential\|pipelined`, `--timeout-s`, `--encoder-ranks`, `--json-out` |
| `run_bench.py` | Shard-count sweep (shards searched in turn) and `fit_scaling_law` |
| `run_bench_single.py` | Unsharded Flat baseline |
| `run_scaling.py`, `run_scaling_sweep.sh` | Two-phase strong-scaling kernel and its r × t sweep |
| `run_weak_scaling.sh`, `probe_bandwidth.py`, `probe_compute.py` | Weak scaling, memory bandwidth, compute ceilings |
| `run_pipeline_speedup.sh`, `run_pipeline_encoders.sh`, `run_encoder_scaling.py` | Pipeline vs sequential; encoder replicas |
| `run_shard_sweep_repeated.sh`, `fit_shard_sweep.py` | Repeated shard sweep and its scaling-law fit |
| `check_shard_correctness.py`, `verify_data.py` | Sharded == unsharded on disk; corpus checksums |
| `recover_trec_covid_vectors.py` | Rebuild the trec-covid `vectors.npy` exactly from the scaling cache |
| `reproduce_all.sh`, `demo.sh`, `run_config.py` | Smoke/full tiers, short demo, YAML-driven runs |
| `docker_mpi_sim.sh`, `run_multinode.sh`, `run_scaling_docker.sh` | Container entry points |
| `wan_emulation.sh` | `tc netem` RTT injection (Linux, root) |
| `make_toy_dataset.py` | Synthetic corpus, a zero-network fallback only |

## MPI protocol

Rank 0 encodes, runs the collectives, merges and reranks; ranks 1…S each search one shard.

**Wait-all (`--timeout-s 0`)**, per micro-batch: `bcast(nq)` (0 means stop), `bcast(q_vecs)`,
each shard runs `batch_search_topk(index, q_vecs, M)`, then `gather` to rank 0. At shutdown
every rank issues one final `gather`, so all ranks make the same sequence of collective calls.

**Straggler timeout (`--timeout-s > 0`)** is point-to-point only. Each shard sends
`(batch id, candidate lists)` on one fixed tag; rank 0 polls each waiting shard with
`comm.improbe` + `Message.recv` until the deadline and merges what arrived
(`_gather_with_timeout`). One sender's messages on one tag arrive in send order, so a late
reply is received in a later round, recognised by its batch id and dropped.
`_drain_late_replies` receives replies still owed before the stop broadcast, so no shard stays
blocked in `send`. Matched probes size each receive from the message; mpi4py's `irecv` posts a
fixed 32 KiB buffer, which a 64-query batch at M = 50 exceeds. In standalone mode the timeout
is a `concurrent.futures.wait` over the per-shard searches.

**Never mix the two.** A shard calling `gather()` while rank 0 receives point-to-point leaves
a collective unmatched, which the MPI standard leaves undefined. Over a single-host
transport the eager protocol buffers the payload and the program appears to work; another
transport may deadlock. Only multi-process `mpirun` exercises this path.

**Encoder replicas (`--encoder-ranks E`, pipelined only).** Ranks S+1…S+E encode a static share
of the batches on the CPU (`--gpu-share` stays on the coordinator's GPU) and send the vectors
point-to-point with tag = batch id. Search collectives then run on a sub-communicator of the
coordinator and shard ranks. The encode queue must be deeper than three batches
(`--encode-queue-depth`), or the GPU thread stalls behind a slower CPU-encoded batch.

## Offline build — `scripts/build_index.py`

1. Embed the whole corpus (batched).
2. `hash_partition(ids, S)`.
3. `ThreadPoolExecutor(max_workers=S)`: per shard, `ShardStore.write`, `build_index`
   (train + `add_with_ids`, FAISS OpenMP), `save_index`.

The whole corpus is held in memory before partitioning, so RAM bounds the corpus size
([failures.md](failures.md) F5). Changing only S needs no re-embedding: reload the stored
`vectors.npy`/`ids.npy`, re-partition, rebuild the indexes.

## Strong-scaling kernel — `scripts/run_scaling.py`

Answers a fixed set of pre-encoded queries over the whole corpus on `p = r × t` processing
elements. Rank `i` owns documents with `id mod r == i` and a contiguous slice of the IVF
centroids. Per micro-batch of 120 queries:

1. `Bcast` the batch from rank 0;
2. each rank scores it against its centroid slice → local top-`nprobe` cells;
3. `Allgather` the cell lists; every rank derives the same global top-`nprobe`;
4. each rank scans those cells for its own documents (`search_preassigned`,
   `parallel_mode = 3`) → local top-k;
5. `Gather` to rank 0, merged with `merge_topk_batch`.

One quantizer, trained on the full corpus, is shared, so both phases divide exactly by `r` and
the result equals the sequential IVF search for every `r` (identical score lists for all 3,840
queries). Independent per-shard quantizers lose recall (0.95 → 0.80 at r = 8,
`results/raw/scaling_ivf_flat_independent_shards.jsonl`); replicating the full quantizer
multiplies the coarse phase by `r`. FAISS's BLAS path is disabled, because on macOS it runs on
the shared AMX unit outside OpenMP's control. Each result row holds five timed passes after a
warm-up, per-phase times of the median pass, and the load average.

## Measurement rules

- **Initialisation is outside the timer.** Every driver encodes one batch before timing; with
  the model load inside, Stage 1 read 20–36 ms per query instead of 4–6 ms.
- **Speedup is `T_seq / T_pipe`** from runs of the same code with `--schedule sequential` and
  `pipelined`, never Σ stages / wall: overlapped stages slow each other down and inflate the sum.
- **Comparisons are repeated in alternating order.** On unpinnable P/E cores one run in three
  can be 2× slower; medians of 3–5 runs are reported.
- **Recall is outside the serving path.** Recall@k against the exact index is timed separately
  (`eval_overhead_ms`) by `run_bench.py` and computed after the timer stops by
  `run_bench_mpi.py`.
- **The scaling-law fit reports only what it can identify.** `fit_scaling_law` fits
  `S/QPS ≈ α·ln S + β·RTT + γ`; with a single RTT condition β is collinear with the intercept
  and is reported as exactly 0.

## Confound in the shard sweep

Sweeping S with index parameters fixed changes two other things: `nprobe` stays at 16 while
each shard's clamped `nlist` shrinks, so each shard examines a larger fraction of its index;
and the merged candidate pool grows as S·M. Both raise recall, so the sweep cannot attribute a
recall change to partitioning, and no recall-versus-S trend is reported. Isolating S needs
`nprobe` scaled with `nlist` and `M = M_total / S`.
