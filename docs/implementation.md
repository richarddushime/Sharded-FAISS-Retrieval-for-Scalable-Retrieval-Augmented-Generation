# Implementation Notes

How the code in this repository works, module by module. Companion to
[`codebase_overview.md`](codebase_overview.md), which maps the repository layout, and to
`paper/main.tex`, which reports the measurements. This document describes the current
implementation; it is not a change log.

---

## Parallelism, as implemented

The query path is parallelised at three nested levels. The distinction that matters is
**data parallelism** (the *same* routine over disjoint data) versus **task parallelism**
(*different* algorithms running concurrently on different query micro-batches).

| Level | Kind | Mechanism | Where |
|---|---|---|---|
| 1 | Task ∥ | Encode / search / merge+rerank on different micro-batches | Coordinator threads + bounded queues, `scripts/run_bench_mpi.py` |
| 2 | Data ∥, inter-process | Identical search over disjoint corpus partitions (and centroid slices in the two-phase kernel) | MPI ranks, `run_bench_mpi.py`, `run_scaling.py` |
| 3 | Data ∥, intra-process | The `nq` queries of a micro-batch split over OpenMP threads | FAISS inside each rank, `faiss.omp_set_num_threads(t)` |
| – | Device ∥ | Transformer encoder on the Apple GPU (MPS) | Stage 1, sentence-transformers default device |
| – | Data ∥, offline build | Identical index-build routine per shard | `ThreadPoolExecutor` in `scripts/build_index.py` |
| – | Data ∥, merge | Python `ThreadPoolExecutor` two-level merge | `parallel_merge_topk` |

How the threads are mixed with MPI:

- **OpenMP inside FAISS (shard ranks).** For a micro-batch of `nq` queries, IVF search opens
  one OpenMP parallel region and splits the queries into `t` contiguous blocks; each thread
  runs the coarse and scan phases for its queries with a private heap, reading the shared
  index without locks. The only synchronisation is the barrier at the end of the region, so
  single-query calls give the threads nothing to do. `run_scaling.py` uses `nq = 120`, which
  divides evenly by every tested `t`, and calls `search_preassigned` with
  `parallel_mode = 3` so the second phase splits queries the same way. It also disables
  FAISS's BLAS path, which on macOS runs on the shared AMX unit outside OpenMP's control.
- **Python threads (coordinator).** The pipeline's stage threads share the GIL, which torch,
  FAISS and blocking MPI calls release and BM25, merging and pickling hold. Only the main
  thread calls MPI (funneled use of `MPI_THREAD_MULTIPLE`).
- **Constraint.** torch and the FAISS wheel each bundle `libomp`; a process with both
  livelocks or crashes with more than one thread (`failures.md` F2/F4). Processes that encode
  run FAISS single-threaded; multi-threaded FAISS lives only in shard ranks, which never load
  torch.

### The four stages

Genuine task parallelism requires the stages to be *algorithmically distinct*, not the same
routine over different data:

| Stage | Algorithm | Data structures | Entry point |
|---|---|---|---|
| 1 — Encode | Transformer forward pass (attention + MLP) | Dense float32 matrices | `Encoder.encode_texts()` |
| 2 — Search | IVF probing / HNSW traversal | Inverted file or graph index | `batch_search_topk()` → FAISS C++/OpenMP |
| 3 — Merge | Bounded min-heap over ranked lists | Binary heap, float comparisons | `parallel_merge_topk()` |
| 4 — Rerank | BM25 lexical scoring over token bags | Sparse counters, IDF dict | `BM25Index.rerank()` |

Stage 2 is dense approximate distance in ℝ³⁸⁴; Stage 4 is sparse integer term counting with
log arithmetic. They share no data structure, which is what makes the classification correct.

Stages 3 and 4 execute on the **same** coordinator thread (Thread-3). The steady state
therefore has **three** stages active at any instant, not four:

```
Thread-1 (encode)      B₀   B₁   B₂   B₃
Thread-2 (bcast/gather)     B₀   B₁   B₂
Thread-3 (merge+rerank)          B₀   B₁
                                 ↑
                    three stages, three different batches
```

The pipeline is four-stage in decomposition; the concurrency it realises is three-way.

---

## Core library — `src/sharded_faiss/`

### `config.py` — frozen configuration dataclasses

`IndexConfig`, `ShardConfig`, `BuildConfig`, `PipelineConfig`, `QueryConfig`, `PathsConfig`.
All `frozen=True`, so a configuration cannot drift mid-run. `PipelineConfig` fixes the stage
numbering used throughout the package and the report:

```python
mpi_batch_size: int = 16       # queries per MPI bcast/gather round
merge_threads: int = 4         # workers for parallel_merge_topk
use_rerank: bool = True        # enable BM25 Stage 4
timeout_s: float = 0.0         # 0 = wait-all; >0 = straggler cutoff
encode_queue_depth: int = 3    # pre-encoded batches buffered
result_queue_depth: int = 3    # gathered results buffered before merge
```

The two queue depths are what make overlap possible: depth 1 would serialise the pipeline.

### `index/faiss_factory.py` — index construction

Supports four families through `IndexConfig.kind`: `flat`, `ivf_flat`, `hnsw_flat`, `ivf_pq`.
Every index is wrapped in `faiss.IndexIDMap2` so shard-local FAISS positions map back to
**global** corpus ids — without this the merge would compare incomparable identifiers.

`_effective_nlist()` guards against a degenerate quantiser on small shards. Clamping `nlist`
down to `n` gives one training point per centroid, which is close to useless for recall. The
clamp instead honours the smallest of: what was requested, what keeps ≥39 training points per
centroid, and FAISS's `nlist ≈ 4√n` guidance. On shards of 3,000/1,500/750/375 vectors this
yields 39–42 points per cluster rather than 1.

### `index/search.py` — batched search

```python
def batch_search_topk(index, query_matrix, top_k) -> BatchSearchResult:
    # query_matrix: (nq, d) — one FAISS call, not nq calls
```

Shard ranks pass the whole micro-batch as a matrix. This is what engages FAISS's internal
OpenMP pool; per-query calls would leave those threads idle and pay call overhead `nq` times.
`SearchResult` / `BatchSearchResult` are frozen views over the returned `(ids, scores)`.

### `merge/topk.py` — two-level parallel merge

```python
def parallel_merge_topk(cands, k, n_threads=4):
    # Phase 1: T threads each reduce a disjoint chunk of the S lists → local top-k
    # Phase 2: one sequential pass merges the T partials
    # Cost: O((S/T)·M·log k) parallel + O(T·log k) sequential
```

Falls back to sequential `merge_topk` when `n_threads <= 1` or `len(cands) <= n_threads`.

Correctness rests on top-*k* selection being associative over the candidate set: the top-*k*
of the top-*k*s of disjoint subsets is the top-*k* of the whole. Given deterministic
tie-breaking, thread count is a performance parameter only — asserted directly in
`tests/test_merge_topk.py`, which requires identical output for every `T`.

### `rerank/bm25.py` — Stage 4

`BM25Index.build(texts, ids)` tokenises the corpus and computes the IDF table once, offline.
`rerank(query, cand_ids, k)` rescores only the merged candidates at query time.

Two costs scale differently and are easily conflated: **query-time scoring** grows with the
candidate count `O(S·M)` and is independent of `N`, whereas the **resident index** scales with
the full corpus and does not shard at all. The reranker is therefore the coordinator's memory
ceiling (see Limitations).

Defaults `k1=1.5`, `b=0.75`.

### `shard/partition.py` and `shard/storage.py`

`hash_partition(ids, shard_count)` assigns documents by a stable hash of the id, so a
document's shard is a pure function of its id — reproducible across builds, no coordination
needed. `ShardStore` owns the on-disk layout: `vectors.npy`, `ids.npy`, `meta.jsonl`.

### `distributed/mpi_topology.py`

`MpiTopology` derives coordinator/shard roles from `(rank, size, shard_count)` and
`validate()` rejects any launch whose rank count does not match the requested shard count —
`size` must equal `shard_count + 1`. A mismatched `mpirun -np` fails immediately rather than
silently searching a subset of the corpus.

### `observability/metrics.py`

`StageTimes` carries six fields, splitting Stage 2 into its communication and compute parts:

```python
encode_s   # Stage 1
fanout_s   # Stage 2a — MPI broadcast of query vectors
search_s   # Stage 2b — FAISS ANN on shard ranks
gather_s   # Stage 2c — MPI gather of candidate lists
merge_s    # Stage 3
rerank_s   # Stage 4
```

`PipelineStats` accumulates them and derives the concurrency evidence:

```python
sequential_sum_s  = Σ stage times
overlap_savings_s = max(0, sequential_sum_s - wall_s)
pipeline_speedup  = sequential_sum_s / wall_s
```

Sequential execution satisfies `Σ stages == wall` exactly, so a positive `overlap_savings_s`
can only arise from stages running at the same time: it is evidence of *overlap*. It is not a
speedup estimate. Overlapped stages slow each other down (in the pipelined runs encoding is
6% slower standalone and 22% slower under MPI), and those inflated times enter
`sequential_sum_s`, so `pipeline_speedup` reports 1.13–1.19× where the measured speedup
against `--schedule sequential` is 1.06× and 0.97×. Speedup is therefore reported only as
`T_seq / T_pipe`.

---

## MPI protocol

Ranks: rank 0 is the coordinator (encode, collectives, merge, rerank, metrics); ranks 1…S
each own one shard and do local search only.

**Wait-all path** (`timeout_s == 0`), per micro-batch:

1. `comm.bcast(nq, root=0)` — query count; `0` terminates
2. `comm.bcast(q_vecs, root=0)` — float32 `(nq, d)`
3. shard ranks: `batch_search_topk(index, q_vecs, M)`
4. `comm.gather(batch_results, root=0)`
5. coordinator pushes results onto the merge queue

**Straggler path** (`timeout_s > 0`) uses point-to-point operations *exclusively*: each shard
sends `(batch id, candidate lists)` on one fixed tag (`_send_reply`); the coordinator polls each
shard with a matched probe (`comm.improbe` + `Message.recv`) until the deadline and merges
whatever arrived (`_gather_with_timeout`). Because one rank's messages on one tag arrive in
send order, a reply that missed its deadline is received in a later round, recognised by its
batch id and dropped; `_drain_late_replies` collects any still owed before the stop broadcast,
so no shard is left blocked in its send. Matched probes also size each receive from the
message, where mpi4py's `irecv` uses a fixed 32 KiB buffer that a 64-query micro-batch at
`M = 50` already exceeds.

The two paths must not be mixed. Every rank in a communicator must issue the same sequence of
collective calls, so a shard calling `comm.gather()` while the coordinator drains the round
point-to-point leaves the shard-side collective unmatched — undefined behaviour under the MPI
standard. Under a single-host transport this produces **no observable symptom**: Open MPI's
eager protocol may buffer the small payload without requiring the receiver to synchronise, so
the invalid program runs to completion and returns results of the expected shape. That is not
evidence of correctness. A different implementation, message size or transport is free to
deadlock instead. The shard side therefore issues no collective on this path.

Validating it requires multi-process `mpirun`; the threads-only standalone mode contains no
MPI calls and cannot exercise it.

---

## Offline index build — `scripts/build_index.py`

```
1. embed the corpus                      (batched, sequential)
2. hash_partition(ids, S)                (assign each doc to a shard)
3. ThreadPoolExecutor(max_workers=S):    (data parallelism at build time)
     ShardStore.write(ids, vectors, meta)
     build_index(cfg, vectors, ids)      (FAISS train + add, uses OpenMP)
     save_index(index, path)
```

The whole corpus is materialised in memory before partitioning, which bounds reachable corpus
size to available RAM. `scripts/build_indexes_sweep.py` wraps this to build several shard
counts in one pass.

---

## Entry points

| Command | What it runs |
|---|---|
| `make test` | the pytest suite, offline, no model download |
| `make smoke` | full offline reproduction tier |
| `make full` | measure on this machine (`DATASET=`, `SHARDS=`) |
| `make docker-sim` | all ranks in one Linux container with Open MPI |
| `make docker-multinode` | one rank per container over TCP, still one host |
| `make scaling` | strong-scaling sweep, three index types |
| `make pipeline-speedup` | pipelined vs sequential schedule |
| `make figures` / `make paper` | regenerate `paper/figures/` and build `main.pdf` |
| `make dashboard` | observability UI on `:5050` |

Direct scripts:

- `scripts/run_bench_single.py` — centralized baseline, one Flat index
- `scripts/run_bench.py` — shard-count sweep, plus `fit_scaling_law`
- `scripts/run_bench_mpi.py` — the pipeline, in both standalone-threads and `mpirun` modes;
  `--schedule sequential` runs the same stages one batch at a time (the speedup baseline),
  `--json-out` appends a result row
- `scripts/run_scaling.py` / `scripts/run_scaling_sweep.sh` — strong-scaling kernel and its
  sweep over `r` ranks × `t` threads (see below)
- `scripts/run_pipeline_speedup.sh` — sequential vs pipelined, standalone and MPI
- `scripts/run_shard_sweep_repeated.sh` — repeated shard sweep with alternating order
- `scripts/probe_bandwidth.py` — aggregate memory bandwidth vs processes
- `scripts/ingest_beir.py` — fetch a BEIR corpus into `{id, text}` plus queries and qrels
- `scripts/check_shard_correctness.py` — sharded vs centralized equality on disk
- `scripts/verify_data.py` — check corpora and indexes against `docs/data_manifest.json`
- `scripts/run_config.py` — run any script from a YAML config
- `scripts/wan_emulation.sh` — `tc netem` RTT injection (Linux, root)

`scripts/make_toy_dataset.py` is retained as a zero-network last resort. It is not wired into
any default corpus path: synthetic text has no relevance structure to measure recall against.

---

## Strong-scaling kernel — `scripts/run_scaling.py`

Measures the time to answer a fixed workload of pre-encoded queries over the whole corpus on
`p = r × t` processing elements. Layout is SPMD: every rank owns the documents with
`id % r == rank` and a contiguous slice of the IVF centroids; rank 0 also broadcasts and
merges. Per micro-batch:

1. `Bcast` the query batch from rank 0;
2. each rank scores the batch against its centroid slice → local top-`nprobe` cells;
3. `Allgather` the cell lists; every rank merges them to the same global top-`nprobe`;
4. each rank scans those cells for its own documents (`search_preassigned`) → local top-k;
5. `Gather` the local top-k on rank 0, merged with the vectorised `merge_topk_batch`.

One quantizer is trained on the full corpus and shared, so both compute phases divide exactly
by `r` and the result equals the sequential IVF search for every `r` (checked: identical score
lists for all 3,840 queries at r = 1 and 4, and against FAISS's own unsharded search). Two
alternatives were measured and rejected: independent per-shard quantizers with `nlist/r` cells
probed `nprobe/r` times keep work constant but lose recall (0.95 → 0.80 at r = 8,
`results/raw/scaling_ivf_flat_independent_shards.jsonl`); replicating the full quantizer keeps
the result but multiplies the coarse phase by `r`. No encoder is loaded, so torch never
enters these processes. Each row of `results/raw/scaling_<kind>.jsonl` records the five timed
passes, the per-phase times of the median pass, per-rank compute time and the load average.

---

## Measurement hygiene

Five properties are enforced in the benchmark drivers, all of which would otherwise corrupt
reported numbers without changing the output:

**One-off initialisation is outside the timer.** The encoder loads its model lazily; inside
the timer that multi-second load was charged to Stage 1 (35.5 / 19.8 / 21.8 ms per query in
`scifact_bench.jsonl` against 4–6 ms steady state) and pulled pipeline speedup towards 1. All
drivers encode one batch before timing; `run_scaling.py` times only passes after a warm-up.

**Speedup is measured against a sequential run**, not inferred from summed stage times (see
`observability/metrics.py` above).

**Comparisons are repeated, in alternating order.** On the heterogeneous, unpinnable cores of
the reference machine one run in three can be 2× slower; a single-run sweep recorded a 35%
gain at S = 2 on trec-covid that the repeated sweep does not reproduce.

**Recall evaluation is excluded from the serving path.** Recall@k is computed against an exact
gold index — a search that exists only for evaluation. Timed on the pipeline's critical-path
clock it inflates `wall_s` without entering `sequential_sum_s`, deflating QPS, latency and
overlap savings. Because the bias does not shrink with shard count, it distorts the *shape* of
a fitted scaling curve rather than displacing it uniformly. The sweep driver times it separately as
`eval_overhead_ms` and excludes it; the pipeline driver computes recall after the timer stops,
because subtracting a search that ran concurrently with encoding from wall time would assume
it ran serially.

**The scaling-law fit reports what it can identify.** `fit_scaling_law` fits
`S/QPS ≈ α·log S + β·RTT + γ` only when the input spans more than one RTT condition; otherwise
β is collinear with the intercept and is reported as exactly `0`, a statement about the data
rather than a finding about networks. `run_bench.py --rtt-ms` records the condition per run.
`tests/test_scaling_law.py` checks both behaviours against data synthesised from known
coefficients.

MPI fan-out and gather are recorded in `StageTimes` (`fanout_s`, `gather_s`); the superseded
`results/raw/pipeline_stages.json` predates that and says so.

---

## Experimental-design confound

Sweeping shard count with index and query parameters held fixed varies two quantities that
have nothing to do with sharding. `nprobe` stays at 16 while the effective `nlist` falls with
shard size, so the *fraction* of each shard's index examined rises with `S`; and each shard
returns `M` candidates regardless of `S`, so the candidate pool grows linearly in `S`. Both
move in the same direction as measured recall, so the sweep cannot separate partitioning from
examining more data with a larger budget.

**No recall-versus-shard-count trend is reported.** Isolating `S` requires holding the
examined fraction constant (scaling `nprobe` with the clamped `nlist`) and the total candidate
budget constant (`M = M_total/S`). That controlled sweep is future work.

---

## Tests — `tests/`

150 tests pass and 6 full-tier tests skip; offline, no corpus or model required.
Run with `make test`.

| File | Property |
|---|---|
| `test_sharded_equivalence.py` | sharded top-k == centralized top-k for exact indexes and `M ≥ k` |
| `test_merge_topk.py` | merge invariance to thread count; ties; empty lists; `k` > available |
| `test_partition.py` | partition is a balanced disjoint cover |
| `test_index_and_search.py` | index families; `_effective_nlist` clamp; `-1` padding never ranked |
| `test_bm25.py` | empty query; all-OOV tokens; scoring |
| `test_topology_and_metrics.py` | rank-role validation; overlap arithmetic |
| `test_scaling_law.py` | 2- vs 3-parameter fit selection against known coefficients |
| `test_results_integrity.py` | committed results parse and stay self-consistent |
| `test_experiment_specs.py` | every `experiments/*.yaml` is well formed and its outputs exist |

---

## Experiment specifications — `experiments/`

`E01`…`E08` are declarative YAML specs, each carrying an `id`, the `claim` it tests, a `tier`
(`smoke` or `full`), a `paper_ref`, `setup` and `steps` commands, expected `outputs`, and
`verify` commands. `tests/test_experiment_specs.py` validates them and checks that committed
outputs exist.

| Spec | Claim |
|---|---|
| E01 | sharded results equal centralized results |
| E02 | throughput and recall versus shard count |
| E03 | task-parallel overlap is positive and grows with per-shard work |
| E04 | WAN RTT sensitivity (makes β identifiable) |
| E05 | straggler timeout trades recall for tail latency |
| E06 | index-family ablation |
| E07 | rerank ablation |
| E08 | corpus scale — the `scifact` / `trec-covid` contrast |

`E03` deliberately pins `--max-docs 50000`: it documents the committed overlap measurements,
which were taken on a slice rather than the full corpus.

---

## Deployment topologies — `docker/`, `k8s/`

| Topology | File | What it demonstrates |
|---|---|---|
| Single container, S+1 ranks | `docker-compose.yml`, `docker/Dockerfile` | reproducible Open MPI run without a cluster |
| One container per rank | `docker/compose.multinode.yml`, `docker/Dockerfile.multinode` | ranks in separate namespaces over TCP |
| Kubernetes job | `k8s/job-mpi-sim.yaml` (PVC), `k8s/job-mpi-sim-emptydir.yaml` | the same simulation as a batch job |

The container-per-rank topology replaces the shared-memory transport with TCP while holding
image, host, shard count and thread count fixed. It is **not a multi-node result**: containers
share one kernel, traffic stays on loopback, and there is no failure isolation. Read
`docker/README.multinode.md` before citing anything it produces — the image embeds an SSH key
for rank launch and must not be pushed to a registry.

Corpus defaults: `job-mpi-sim.yaml` uses `trec-covid` (~171k docs), amortising the download
across retries via its PVC. `job-mpi-sim-emptydir.yaml` keeps `scifact` (~5k) since nothing
persists between runs. Both accept `BEIR_MAX_DOCS`.

---

## Results layout — `results/`, `profiling/`, `paper/`

```
results/raw/         measured output, committed
  scifact_bench.jsonl, trec_covid_bench.jsonl
  overlap_runs.json, pipeline_stages.json
  probe_confound.json, transport_comparison.json
results/processed/   fitted scaling coefficients
profiling/           cProfile output, call graphs, summary.md
paper/gen_assets.py  regenerates every figure and table from results/raw/
```

`paper/gen_assets.py` hardcodes no numbers: every figure and table in the report is derived
from the committed JSON. It sets `SOURCE_DATE_EPOCH` so PDF output is byte-reproducible.

Profiling uses `cProfile` rather than `gprof`: the application has no compiled sources (29
Python modules), and its one native component, FAISS, is a prebuilt wheel. `gprof2dot` and
Graphviz render the call graphs, reading `pstats` natively. `cProfile` sees Python frames
only, so time inside FAISS's C++ appears as a single built-in entry and Stage 2's share is a
lower bound on true FAISS cost.

---

## Limitations

**Architectural**

1. **BM25 lives entirely on the coordinator.** Its index scales with `N` while every other
   stage scales with `N/S`, so at large `N` the reranker — not the FAISS shards — becomes the
   binding memory constraint. Fix: distribute text to shards and score local candidates before
   the gather. The build also loads every shard's `meta.jsonl` sequentially.
2. **The straggler timeout has no acknowledgement path.** A late reply is received and
   dropped in a later round, but the shard is never told, so it cannot skip work the
   coordinator will discard. A shard that never replies (a crashed process) blocks the final
   drain before shutdown; surviving that needs MPI fault tolerance.

**Experimental**

3. **Single host.** Every measurement runs on one machine, which shares memory bandwidth,
   cores and one GPU among all ranks. Multi-node scaling and network costs are not measured;
   the measured limits are in [`single_machine_limits.md`](single_machine_limits.md).
4. **Heterogeneous, unpinned cores.** 4 performance + 6 efficiency cores; work is divided
   statically, so every speedup curve changes slope at p = 5.
5. **Repetitions.** Strong scaling: 5 timed passes; pipeline and repeated sweep: 3 runs. The
   transport comparison and the older `*_bench.jsonl` sweeps are single runs.
6. **Single-client workload.** Queries come from one driver process, so overlap is measured
   across successive micro-batches rather than concurrent clients.
7. **Confounded quality sweep.** See above; no recall-versus-`S` effect is reported.
8. **No external baseline.** No comparison against a managed vector database.

Corpora beyond 171,332 documents were not reached on this hardware. Build failures
encountered at that scale are recorded in [`failures.md`](failures.md).

---

## Future work

Ordered by what each unblocks. The machinery exists; what is missing is hardware and runs.

1. **Multi-node deployment** — gives each rank its own memory system (the bound on the
   single-machine curves), exercises a real network, and with a GPU per node allows
   replicated encoders, the only route to an end-to-end speedup well above 1.1×.
2. **Controlled quality sweep** for the independent-shard serving indexes (the two-phase
   kernel already holds work and result constant).
3. **WAN emulation across several RTT conditions** — makes β identifiable.
4. **Denser sweeps** — more shard counts, and corpus size subsampled *within* one corpus so
   content is held fixed while scale varies.
5. **Index-family comparison** — `faiss_factory.py` supports all four; the sweep is not run.
6. **Work division proportional to core speed**, or dynamic scheduling of query blocks, to
   remove the efficiency-core step at p = 5.
7. **Distributed BM25** — score candidates on the shard that owns them, removing the
   coordinator memory bound.
