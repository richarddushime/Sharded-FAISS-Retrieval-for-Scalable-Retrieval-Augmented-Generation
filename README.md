# Sharded FAISS Retrieval for Scalable Retrieval-Augmented Generation

**Course**: High Performance Computing — Università degli Studi di Messina  
**Author**: Dushime Mudahera Richard  
**Supervisor**: Prof. Salvatore Distefano

---

Horizontally sharded FAISS-based vector retrieval for RAG, implementing all four HPC parallelism dimensions required by the course.

## Parallelism Axes

| Dimension | What runs in parallel | Where |
|---|---|---|
| **Data ∥ (inter-node)** | Same FAISS ANN on disjoint corpus partitions | MPI ranks 1…S |
| **Data ∥ (offline)** | Same index build on disjoint shard data | `ThreadPoolExecutor` in `build_index.py` |
| **Task ∥ Stage 1** | Transformer neural-net inference (embedding) | Thread-1 on coordinator |
| **Task ∥ Stage 2** | IVF/HNSW graph traversal + quantized distance | MPI bcast/gather + shard ranks |
| **Task ∥ Stage 3** | Heap sort over shard candidate lists | Thread-2 (`parallel_merge_topk`) |
| **Task ∥ Stage 4** | BM25 TF×IDF lexical scoring — *different algorithm* | Thread-2, after merge |
| **Intra-node (shard)** | FAISS OpenMP batch search across `nq` queries | `OMP_NUM_THREADS` / `faiss.omp_set_num_threads` |
| **Intra-node (coord)** | `ThreadPoolExecutor` parallel merge | `parallel_merge_topk` in coordinator |

**Key distinction**: Data parallelism = same ANN op, different data. Task parallelism = different algorithms (neural net, graph traversal, heap sort, TF×IDF) running concurrently on different query batches via thread queues.

### Pipeline timeline (steady state)

```
Thread-1 (Enc):    [enc B0]          [enc B1]          [enc B2]
MPI thread:                [bcast0][gather0][bcast1][gather1][bcast2]
Thread-2 (Merge):                           [merge+rerank B0] [merge+rerank B1]
Shard ranks:                       [srch B0 (OMP)]  [srch B1 (OMP)]
```

`enc(B_{i+1})` overlaps with shard search of `B_i`; `merge+rerank(B_{i-1})` overlaps with the next search round. Overlap savings = `T_enc + T_merge + T_rerank` hidden behind `T_search`.

---

## Project Layout

```
src/sharded_faiss/
  config.py              — IndexConfig, PipelineConfig, BuildConfig
  embed/encoder.py       — sentence-transformers wrapper
  index/
    faiss_factory.py     — build/load FAISS indexes (Flat, IVF, HNSW, PQ)
    search.py            — search_topk, batch_search_topk (OpenMP)
  merge/topk.py          — merge_topk, parallel_merge_topk (ThreadPoolExecutor)
  rerank/bm25.py         — BM25Index: lexical reranker (Stage 4, distinct algorithm)
  shard/partition.py     — hash_partition
  shard/storage.py       — ShardStore (vectors.npy, ids.npy, meta.jsonl)
  distributed/
    mpi_topology.py      — MpiTopology (coordinator/shard rank roles)
  observability/
    metrics.py           — StageTimes, PipelineStats, Timer

scripts/
  make_toy_dataset.py    — generate synthetic JSONL corpus
  build_index.py         — embed + build per-shard indexes (parallel build)
  run_bench_single.py    — single-node FAISS baseline
  run_bench_mpi.py       — 4-stage pipeline benchmark (standalone + MPI)
  run_bench.py           — multi-shard sweep with per-stage timing table
  run_config.py          — YAML-driven config runner
  wan_emulation.sh       — tc/netem WAN RTT emulation helper
```

---

## Quickstart

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e .
```

### 1. Generate toy corpus

```bash
python scripts/make_toy_dataset.py --out data/toy.jsonl --n 3000
```

### 2. Build sharded indexes (parallel, with OpenMP)

```bash
# S=4 shards, IVF-Flat index, 4 FAISS OpenMP threads per shard build
python scripts/build_index.py \
  --input-jsonl data/toy.jsonl \
  --out indexes/toy/s4 \
  --shards 4 \
  --index-kind ivf_flat \
  --omp-threads 4
```

### 3. Standalone benchmark (4-stage pipeline, no MPI required)

```bash
python scripts/run_bench_mpi.py \
  --index-root indexes/toy/s4 \
  --shards 4 \
  --mpi-batch 16 \
  --merge-threads 4 \
  --use-rerank \
  --omp-threads 4
```

Output includes per-stage timing and pipeline overlap savings:
```
Sharded-pipeline (standalone) results: q=200 shards=4 mean_recall@10=1.0000 ... eval_overhead_ms=...
[standalone-pipeline] pipeline report: QPS=... overlap_savings=...ms speedup=...x
  stage_avg: encode=...ms search=...ms merge=...ms rerank=...ms
```
`eval_overhead_ms` is the exact gold-index recall search — timed separately and excluded from QPS/`overlap_savings`, since it's an evaluation cost, not a pipeline stage.

### 4. MPI multi-rank (5 ranks = 1 coordinator + 4 shards)

```bash
mpirun --oversubscribe -np 5 python scripts/run_bench_mpi.py \
  --index-root indexes/toy/s4 \
  --shards 4 \
  --mpi-batch 16 \
  --merge-threads 4 \
  --use-rerank \
  --omp-threads 4
```

With straggler timeout (recall vs p99 trade-off):
```bash
mpirun --oversubscribe -np 5 python scripts/run_bench_mpi.py \
  --index-root indexes/toy/s4 \
  --shards 4 \
  --timeout-s 0.05
```

### 5. Shard-count sweep with per-stage table

```bash
# build indexes for s1, s2, s4 first, then:
python scripts/run_bench.py \
  --index-base indexes/toy \
  --shards-list 1,2,4 \
  --merge-threads 4 \
  --use-rerank \
  --out results/bench.jsonl
```

Prints a table with columns: `Shards | Recall | p50ms | p99ms | QPS | enc_ms | srch_ms | merg_ms | rerank_ms | seq_sum_ms`

---

## Docker Compose (recommended for simulation)

```bash
docker compose build
docker compose run --rm mpi-sim
```

Custom flags:
```bash
docker compose run --rm mpi-sim 4 --mpi-batch 16 --use-rerank --queries 200
```

---

## Kubernetes

```bash
kubectl apply -f k8s/namespace.yaml
kubectl apply -f k8s/job-mpi-sim-emptydir.yaml
kubectl -n sharded-faiss logs job/sharded-faiss-mpi-sim -f
```

---

## WAN / RTT Emulation

```bash
# Linux only (requires root for tc/netem)
sudo bash scripts/wan_emulation.sh add 50ms   # add 50 ms RTT
mpirun -np 5 python scripts/run_bench_mpi.py ...
sudo bash scripts/wan_emulation.sh del        # remove emulation
```

To recover the RTT term (β) in the proposal's scaling law `QPS ≈ S/(α·logS + β·RTT)`,
run `scripts/run_bench.py --rtt-ms <N>` once per emulated RTT condition (0, 50, 100, ...)
so each result records what network condition it was collected under; `fit_scaling_law`
fits β automatically once the combined results span more than one RTT value — otherwise
it falls back to the 2-parameter local fit and reports β=0.

---

## Key Design Decisions

- **BM25 vs ANN**: Stage 4 (BM25) is the "algorithmically distinct task" required for true task parallelism. ANN uses dense float32 cosine distance; BM25 uses sparse integer TF×IDF — completely different data structures, numerical operations, and memory access patterns.
- **Non-blocking straggler timeout**: uses MPI `irecv`/`isend` point-to-point only — never mixed with the collective `comm.gather()` used on the no-timeout path, since a rank calling a collective while another only does point-to-point is a mismatched call count (undefined behavior in the MPI standard, and a real bug we found and fixed during review). Coordinator polls with `Request.test()` until deadline, then cancels. Correct for shared-memory MPI; a real WAN deployment still needs an ACK handshake so a cancelled shard learns its result was dropped.
- **Parallel merge**: `parallel_merge_topk` reduces merge complexity from `O(S·M log k)` to `O((S/T)·M log k + T log k)` using `ThreadPoolExecutor`.
- **FAISS batch search**: `batch_search_topk(index, q_matrix, k)` passes `(nq, d)` to FAISS which uses its internal OpenMP pool — intra-node data parallelism across queries within one shard.

---

*Data, indexes, results, and `.cache/` directories are git-ignored.*
