# Codebase Overview

This document maps the repository structure, the runtime dataflow, and how all four HPC parallelism axes are realised in the code.

---

## Parallelism taxonomy

| Axis | Algorithm | Where in code |
|---|---|---|
| **Data ∥ inter-node** | Same FAISS ANN on disjoint corpus partitions | MPI ranks 1…S (`run_bench_mpi.py`) |
| **Data ∥ offline** | Same index build on disjoint shard data | `ThreadPoolExecutor` in `build_index.py` |
| **Task ∥ Stage 1** | Transformer neural-net inference | Thread-1 on coordinator (`Encoder`) |
| **Task ∥ Stage 2** | IVF/HNSW graph traversal + quantised distance | MPI bcast/gather + shard FAISS calls |
| **Task ∥ Stage 3** | Heap sort over score-ranked candidate lists | Thread-3 (`parallel_merge_topk`) |
| **Task ∥ Stage 4** | BM25 lexical scoring over token bags | Thread-3 (`BM25Index.rerank`) |
| **Intra-node (shard)** | FAISS OpenMP batch search | `batch_search_topk` → `index.search(matrix)` |
| **Intra-node (coord)** | Python `ThreadPoolExecutor` two-level merge (not OpenMP) | `parallel_merge_topk` in coordinator |

**Key distinction:**
- Data parallelism = *same* algorithm, *different* data partition.
- Task parallelism = *different* algorithms (neural net, graph traversal, heap sort, BM25 lexical scoring) running concurrently on *different* query batches via thread queues.

---

## Architecture — end-to-end

```mermaid
flowchart TD
  subgraph offline[Offline — Parallel Index Build]
    corpus[Corpus JSONL] --> embed[Embed Corpus\nsentence-transformers]
    embed --> partition[Hash Partition\nby doc id]
    partition --> parallel_build[ThreadPoolExecutor\nS workers in parallel]
    parallel_build --> s1[Shard 0\nvectors + FAISS index]
    parallel_build --> s2[Shard 1\nvectors + FAISS index]
    parallel_build --> sN[Shard S-1\nvectors + FAISS index]
  end

  subgraph online[Online — 4-Stage Task-Parallel Pipeline]
    direction LR
    enc[Stage 1\nEncoder\nThread-1] --> mpi[Stage 2\nMPI bcast/gather\n+ shard FAISS OMP]
    mpi --> merge[Stage 3\nParallel heap merge\nThread-3]
    merge --> rerank[Stage 4\nBM25 reranking\nThread-3]
    rerank --> out[Top-k results]
  end

  offline --> online
```

---

## Pipeline timeline (steady state)

```
Thread-1  (Enc):   [enc B0]         [enc B1]         [enc B2]
Thread-2 (MPI):            [bcast0][gather0][bcast1][gather1]
Thread-3  (Merg):                           [merge+rerank B0] [merge+rerank B1]
Shard ranks (OMP):         [srch B0]        [srch B1]
                   |-------|-------|-------|-------|-------|
                   t0      t1      t2      t3      t4

pipeline speedup over a sequential run ≤ Σ stage / max stage
(1.12× when encoding is 89% of query time; measured 1.06×)
```

---

## MPI coordinator / shard topology

```mermaid
flowchart LR
  subgraph coord[Rank 0 — Coordinator]
    encT[Thread-1\nEncoder]
    mpiT[Thread-2, main thread\nMPI bcast / gather]
    mergT[Thread-3\nMerger + BM25 Reranker]
    encT -- encoded batch --> mpiT
    mpiT -- gathered candidates --> mergT
  end

  mpiT -->|bcast q_vecs nq×d| shard1[Rank 1\nShard 0\nFAISS+OMP]
  mpiT -->|bcast| shard2[Rank 2\nShard 1\nFAISS+OMP]
  mpiT -->|bcast| shardN[Rank S\nShard S-1\nFAISS+OMP]

  shard1 -->|gather top-M per query| mpiT
  shard2 -->|gather| mpiT
  shardN -->|gather| mpiT

  mergT --> results[Final top-k\n+ recall@k\n+ stage timings]
```

---

## Per-shard disk layout

```mermaid
flowchart TD
  shardDir[shard_XXXX/] --> vectors[vectors.npy\nfloat32 N×D]
  shardDir --> ids[ids.npy\nint64 N]
  shardDir --> meta[meta.jsonl\noriginal text rows]
  shardDir --> faissIdx[faiss.index\nFAISS serialised]
  shardDir --> cfg[index_config.json\nbuild params]
```

---

## Recall@k and gold reference

The gold reference is an exact Flat FAISS index built over all shard vectors concatenated. Recall@k is the fraction of gold IDs recovered by the sharded+reranked pipeline.

```mermaid
flowchart TD
  allVecs[All shard vectors\nconcatenated] --> goldIdx[Gold Index\nFlat exact]
  query[Query text] --> enc2[Encode] --> goldSearch[Gold search top-k] --> goldIds[Gold doc ids]
  enc2 --> pipeline[4-stage pipeline] --> gotIds[Pipeline doc ids]
  goldIds --> intersect[Set intersection]
  gotIds --> intersect
  intersect --> recallK[recall@k = hits / k]
```

Doc IDs are globally stable because shard indexes use `IndexIDMap2` (`add_with_ids`).

The gold-index search is an evaluation-only cost. `run_bench.py` times it separately (`eval_overhead_ms_avg`) and excludes it from QPS and latency; `run_bench_mpi.py` computes recall for all queries after its timer stops, because the search would otherwise run concurrently with encoding and could not be subtracted soundly.

---

## local_top_m vs global_top_k

```mermaid
flowchart LR
  q[Query vector] --> s1[Shard 1\nsearch top-M]
  q --> s2[Shard 2\nsearch top-M]
  q --> sS[Shard S\nsearch top-M]

  s1 --> merge2[parallel_merge_topk\nT threads, heap sort]
  s2 --> merge2
  sS --> merge2

  merge2 --> rerank2[BM25 rerank\nstage 4]
  rerank2 --> out2[Return top-k]

  noteM[M ≥ k\nlarger M → better recall\nbut more comms + merge work] -.-> s1
```

---

## Latency decomposition

```mermaid
flowchart TD
  start[per-query wall clock] --> enc3[Stage 1: encode\ntransformer inference]
  enc3 --> fanout[Stage 2a: MPI bcast\nfan-out query vectors]
  fanout --> search[Stage 2b: shard FAISS search\nOMP batch, top-M per shard]
  search --> gather[Stage 2c: MPI gather\ncollect candidate lists]
  gather --> merge3[Stage 3: parallel heap merge\nThreadPoolExecutor T threads]
  merge3 --> rerank3[Stage 4: BM25 rerank\nlexical scoring over token bags]
  rerank3 --> stop[record latency\ncompute recall]
  stop --> stats[p50/p95/p99 and QPS\nper-stage avg ms\noverlap_savings ms]
```

`overlap_savings = max(0, sequential_sum_of_stages − wall_time)` shows that stages overlapped, but it is not a speedup: overlapped stages slow each other down and their inflated times enter the sum. The pipeline speedup is measured as `T_seq / T_pipe` by running the same driver with `--schedule sequential` and `--schedule pipelined` (`scripts/run_pipeline_speedup.sh`). Recall is computed after the timer stops.

---

## File map

### Core library — `src/sharded_faiss/`

```
config.py
  IndexConfig     — FAISS index params (kind, dim, nlist, nprobe, omp_threads)
  PipelineConfig  — pipeline knobs (mpi_batch_size, merge_threads, use_rerank, timeout_s, queue depths)
  BuildConfig     — offline build params (parallel_build flag)
  QueryConfig     — query-time params

embed/encoder.py
  Encoder         — sentence-transformers wrapper; lazy-loads model, normalises embeddings

shard/partition.py
  hash_partition  — stable id % shard_count assignment

shard/storage.py
  ShardStore      — write/load vectors.npy, ids.npy, meta.jsonl

index/faiss_factory.py
  build_index     — builds Flat / IVF-Flat / HNSW / IVF-PQ; wraps with IndexIDMap2 for stable ids
  _effective_nlist — clamps IVF nlist to shard size (~39+ pts/centroid, sqrt(n) heuristic)
                     instead of collapsing to n (1 pt/cluster) on small shards
  save_index      — serialise index + config JSON
  load_index      — deserialise index
  set_faiss_threads — calls faiss.omp_set_num_threads()

index/search.py
  search_topk         — single query (1, d) → SearchResult
  batch_search_topk   — matrix (nq, d) → BatchSearchResult; triggers FAISS internal OpenMP

merge/topk.py
  CandidateList        — (ids, scores) dataclass
  merge_topk           — sequential min-heap merge, O(S·M log k)
  parallel_merge_topk  — two-level ThreadPoolExecutor merge, O((S/T)·M log k + T log k)

rerank/bm25.py
  BM25Index            — BM25 lexical reranker (Stage 4)
    .build(texts, ids) — builds IDF table, tokenises corpus
    .rerank(query, candidate_ids, top_k) — scores and re-orders candidates
    .score_batch(...)  — returns (score, id) pairs for score fusion

distributed/mpi_topology.py
  MpiTopology          — rank role logic (coordinator_rank=0, shard_id=rank-1)

observability/metrics.py
  StageTimes       — per-query timing struct (encode_s, fanout_s, search_s, gather_s, merge_s, rerank_s)
  PipelineStats    — aggregates StageTimes; computes overlap_savings and pipeline_speedup
  Timer            — context-manager stopwatch (.dt after exit)

io.py
  read_jsonl       — streaming JSONL reader
```

### Scripts — `scripts/`

```
ingest_beir.py          — pull a real BEIR benchmark corpus (scifact = quick/small, trec-covid
                          = clears the N>=100k target): converts corpus.jsonl to this project's
                          {id, text} schema, plus a matching *_queries.jsonl / *_qrels_<split>.tsv
                          (remapped ids) for future recall-against-ground-truth eval, and an
                          *.id_map.json back to the original BEIR _id strings

build_index.py          — embed corpus → hash partition → build S shard indexes in parallel
                          (ThreadPoolExecutor, one worker per shard; FAISS OMP per build)

run_bench_single.py     — single-node FAISS baseline: build index + gold, measure recall/QPS
                          uses Timer for per-operation timing

run_bench_mpi.py        — 4-stage pipeline benchmark (two modes):
  Standalone mode         3-thread pipeline: Enc Thread-1 | Srch Thread-2 | Merg Thread-3
                          straggler timeout via concurrent.futures.wait
  MPI mode (mpirun)       coordinator: 3-thread pipeline (Enc + MPI main + Merger)
                          shard ranks: batch_search_topk (OMP) + gather, or send-only
                          when --timeout-s > 0 (no comm.gather() call on that path —
                          the coordinator polls improbe until a deadline instead and
                          drops late replies by batch id; mixing the two would be a
                          mismatched collective call count)
                          reports eval_overhead_ms (recall-eval time, excluded from QPS)

run_bench.py            — multi-shard sweep with per-stage timing table and scaling law fit
                          --rtt-ms records the network condition a run was collected under
                          outputs JSONL results (+ eval_overhead_ms_avg, rtt_ms) + .fit.json
                          (α, β, γ — β is 0 unless the input spans >1 RTT condition)

check_shard_correctness.py — correctness check: sharded top-k == gold Flat top-k

build_indexes_sweep.py  — builds indexes/DATASET/sS/ for multiple shard counts S

run_config.py           — YAML-driven script runner (works when python not on PATH)

docker_mpi_sim.sh       — container entrypoint: ingest_beir.py pulls BEIR_DATASET (default
                          "trec-covid", ~171k docs; BEIR_DATASET=scifact for a ~5k-doc
                          faster backup) → build indexes → mpirun bench

verify_data.py          — check corpora and indexes against docs/data_manifest.json
                          (sizes, checksums, shard counts); exits non-zero on drift

reproduce_all.sh        — tiered reproduction driver: `smoke` runs offline with no model
                          download; `full` measures on this machine

run_multinode.sh        — brings up docker/compose.multinode.yml (one rank per container
                          over TCP) and runs the bench across it

make_toy_dataset.py     — synthetic corpus generator, kept as a zero-network last resort;
                          not wired into any default corpus path

wan_emulation.sh        — Linux tc/netem RTT/loss emulation helper
```

### Config examples — `configs/`

YAML files passed to `run_config.py` for reproducible experiment runs.

### Deployment — `docker/`, `docker-compose.yml`, `k8s/`

Two container topologies, both on a single host:

- `docker/Dockerfile` + `docker-compose.yml` — the `mpi-sim` service runs all S+1 ranks in
  **one** container over shared-memory MPI. `make docker-sim`.
- `docker/Dockerfile.multinode` + `docker/compose.multinode.yml` — **one rank per
  container**, communicating only over TCP between separate namespaces. `make
  docker-multinode`, driven by `scripts/run_multinode.sh`.
- `k8s/` — namespace + Jobs with `emptyDir` (ephemeral) or PVC (persistent) storage.

The container-per-rank topology is **not a multi-node result**: the containers share one
kernel, traffic stays on loopback, and there is no failure isolation. It isolates the
*transport* while holding everything else fixed. Read `docker/README.multinode.md` before
citing anything it produces — the image embeds an SSH key for rank launch and must not be
pushed to a registry.

### Everything else at the top level

```
tests/          150 offline tests + 6 full-tier skips; `make test`
experiments/    E01-E08 declarative YAML specs (claim, tier, steps, outputs, verify)
results/raw/    committed measurements; results/processed/ holds fitted coefficients
profiling/      cProfile output, gprof2dot call graphs, summary.md
paper/          main.tex plus gen_assets.py, which rebuilds every figure and table
                from results/raw/ with no hardcoded numbers
dashboard/      Flask observability UI; `make dashboard` serves it on :5050
Makefile        the entry point for all of the above; `make help` lists targets
ARTIFACT.md     artifact-evaluation instructions
docs/DATA.md    corpus provenance, checksums, licensing
```

---

## Environment variables

| Variable | Effect |
|---|---|
| `OMP_NUM_THREADS` | FAISS OpenMP thread count on shard ranks |
| `HF_HOME` | Hugging Face model cache directory |
| `HF_TOKEN` | Avoids Hub rate-limits on model download |
| `TOKENIZERS_PARALLELISM` | Set to `false` to avoid tokenizer thread warnings |

---

## How to reproduce the benchmark

The short path is the Makefile:

```bash
make setup     # create .venv and install with dev extras
make test      # offline suite, no model download
make smoke     # full offline reproduction tier
make full      # measure on this machine   [DATASET=scifact SHARDS=1,2,4]
make paper     # regenerate figures, then build paper/main.pdf
```

The same steps by hand:

```bash
# 1. install
python3 -m venv .venv && source .venv/bin/activate && pip install -e ".[dev]"

# 2. get a corpus (real BEIR benchmark data; --list shows sizing options)
python scripts/ingest_beir.py --dataset scifact --out data/scifact.jsonl
#    real N>=100k scaling target instead: --dataset trec-covid (~171k docs)

# 3. build sharded indexes (parallel, with OpenMP)
python scripts/build_index.py \
  --input-jsonl data/scifact.jsonl --out indexes/scifact/s4 \
  --shards 4 --index-kind ivf_flat --omp-threads 4
#    macOS: if this segfaults / prints "OMP: Error #15", torch + faiss-cpu are
#    loading two OpenMP runtimes — prefix with OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE
#    or use Docker Compose (step 6), which avoids it entirely.

# 4. standalone pipeline (no MPI needed — 4-stage thread pipeline)
python scripts/run_bench_mpi.py \
  --index-root indexes/scifact/s4 --shards 4 \
  --mpi-batch 16 --merge-threads 4 --use-rerank

# 5. MPI pipeline (5 ranks = 1 coordinator + 4 shards)
mpirun --oversubscribe -np 5 python scripts/run_bench_mpi.py \
  --index-root indexes/scifact/s4 --shards 4 \
  --mpi-batch 16 --merge-threads 4 --use-rerank

# 6. Docker Compose (recommended for reproducible simulation)
docker compose build && docker compose run --rm mpi-sim
```

Pipeline output includes:
```
Sharded-pipeline (standalone) results: q=200 shards=4 mean_recall@10=... p50_ms=... p95_ms=... p99_ms=... QPS=... eval_overhead_ms=...
[standalone-pipeline] pipeline report:
  queries=200  QPS=...  wall=...ms  seq_sum=...ms
  overlap_savings=...ms  speedup=...x
  stage_avg: encode=...ms search=...ms merge=...ms rerank=...ms
```

`eval_overhead_ms` is the exact gold-index recall search — timed and excluded from `wall`/QPS above, not a pipeline stage.
