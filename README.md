# Sharded FAISS Retrieval for Scalable Retrieval-Augmented Generation

[![CI](https://github.com/richarddushime/Sharded-FAISS-Retrieval-for-Scalable-Retrieval-Augmented-Generation/actions/workflows/ci.yml/badge.svg)](https://github.com/richarddushime/Sharded-FAISS-Retrieval-for-Scalable-Retrieval-Augmented-Generation/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)

**Course**: High Performance Computing — Università degli Studi di Messina  
**Author**: Dushime Mudahera Richard  
**Supervisor**: Prof. Salvatore Distefano

---

Horizontally sharded FAISS-based vector retrieval for RAG, implementing all four HPC parallelism dimensions required by the course.

```bash
make setup     # create .venv and install with dev extras
make smoke     # verify everything offline — under a minute, no downloads
make full      # re-measure on hosting machine (downloads a BEIR corpus)
```

**Evaluating this as a research artifact?** Start with
**[ARTIFACT.md](ARTIFACT.md)** — claims, how to check each one, cost, and
limitations. Supporting documents: [experiments/](experiments/) (one spec per
claim), [docs/DATA.md](docs/DATA.md) (corpus provenance and checksums),
[tests/](tests/) (the offline verification tier), [paper/](paper/) (LaTeX
sources and figures).

## Parallelism Axes

FAISS (Facebook AI Similarity Search) returns, for a query vector, the k most similar of
N stored vectors. The query path (encode → IVF search → merge → BM25 rerank) is
parallelised at three nested levels:

| Level | Kind | What runs in parallel | Where |
|---|---|---|---|
| 1 | **Task ∥** | The four algorithmically different stages, pipelined over successive micro-batches | Coordinator threads + bounded queues |
| 2 | **Data ∥, inter-process** | The same IVF search on disjoint corpus partitions (and, in the two-phase kernel, disjoint centroid slices) | MPI ranks |
| 3 | **Data ∥, intra-process** | The `nq` queries of a micro-batch, split over OpenMP threads | FAISS inside each rank (`faiss.omp_set_num_threads`) |
| – | Device ∥ | Transformer encoder on the Apple GPU (MPS) | Coordinator, Stage 1 |
| – | Data ∥, offline | Same index build per partition | `ThreadPoolExecutor` in `build_index.py` |

Levels 2 and 3 multiply: `r` ranks × `t` threads = `p` processing elements for search.
Data parallelism = same algorithm, different data. Task parallelism = different
algorithms running concurrently on different query batches.

## Results at a glance

Strong scaling of the retrieval kernel on trec-covid (N = 171,332), one Apple M4
(4 performance + 6 efficiency cores), speedup T(1)/T(p) at p = 10:

| Index | Pure OpenMP | Hybrid (2 ranks × 5 threads) | Pure MPI |
|---|---|---|---|
| IVF-SQ8 (compute-dense) | 5.28× | 5.15× | 3.64× |
| IVF-Flat | 2.40× | 2.26× | 1.23× |
| Flat (exact) | 2.22× | 1.56× | 1.51× |

- IVF-SQ8 is near-linear up to the 4 performance cores; uncompressed vectors are
  memory-bandwidth-bound (one core already draws 64 of the 73 GB/s the P-cores share).
- End-to-end, the encoder (GPU) is 89% of query time, so the four-stage pipeline is
  bounded at 1.12× and measures 1.06× against a sequential run.
- What a single machine cannot show (multi-node scaling, network costs, parallel
  encoders) is measured and listed in [docs/single_machine_limits.md](docs/single_machine_limits.md).

### Pipeline timeline (steady state)

```
Thread-1 (Enc):    [enc B0]          [enc B1]          [enc B2]
Thread-2 (MPI):            [bcast0][gather0][bcast1][gather1][bcast2]
Thread-3 (Merge):                           [merge+rerank B0] [merge+rerank B1]
Shard ranks:                       [srch B0 (OMP)]  [srch B1 (OMP)]
```

`enc(B_{i+1})` overlaps with shard search of `B_i`; `merge+rerank(B_{i-1})` overlaps with the next search round. At steady state one batch completes per slowest-stage time, so the pipeline speedup over a sequential run is bounded by `Σ stage / max stage`.

---

## Project Layout

```
ARTIFACT.md              — artifact guide: claims, verification, cost, limitations
Makefile                 — entry points (make setup / smoke / full / test / paper)
CITATION.cff, LICENSE    — how to cite, MIT terms
requirements.lock.txt    — fully pinned environment the results were measured in

src/sharded_faiss/       — the system, organised by pipeline stage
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

scripts/                 — runnable drivers
  ingest_beir.py         — pull a real BEIR corpus (scifact = 5,183 docs,
                           trec-covid = 171,332 docs; both are evaluated)
  build_index.py         — embed + build per-shard indexes (parallel build)
  build_indexes_sweep.py — build a whole shard-count sweep in one call
  run_bench_single.py    — single-node FAISS baseline
  run_bench_mpi.py       — 4-stage pipeline benchmark (standalone + MPI)
  run_bench.py           — multi-shard sweep with per-stage timing table
  run_scaling.py         — strong-scaling kernel (two-phase distributed IVF, r ranks × t threads)
  run_scaling_sweep.sh   — pure OpenMP / pure MPI / hybrid sweep over p = 1…10
  run_pipeline_speedup.sh — pipelined vs sequential schedule, standalone and MPI
  run_shard_sweep_repeated.sh — repeated, order-alternated shard sweep on both corpora
  probe_bandwidth.py     — aggregate memory bandwidth vs number of processes
  run_config.py          — YAML-driven config runner
  check_shard_correctness.py — sharded vs. exhaustive top-k on a real corpus
  verify_data.py         — check corpora against docs/data_manifest.json
  reproduce_all.sh       — one command from clean checkout to the paper's numbers
  wan_emulation.sh       — tc/netem WAN RTT emulation helper

tests/                   — offline pytest suite; no network, no model, <1s
experiments/             — one YAML spec per claim: command, expectation, paper ref
configs/                 — YAML presets for run_config.py

results/
  raw/                   — measurements exactly as the drivers emitted them
  processed/             — values derived from raw (fitted scaling-law coefficients)

paper/
  main.tex               — the HPC project report (single source of record)
  proposal.tex           — the accepted project proposal, kept as a frozen record
  references.bib, Makefile
  gen_assets.py          — regenerates figures AND tables from results/
                           (no hardcoded numbers anywhere)
  figures/               — generated PDFs + figures.manifest.json (provenance)
  tables/                — generated \input-able LaTeX tables

docs/
  DATA.md                — corpus provenance, checksums, licensing
  data_manifest.json     — machine-readable checksums for scripts/verify_data.py
  codebase_overview.md, implementation.md, overview_details.md, medium_article.md
  failures.md            — operational failure log from corpus scaling
  single_machine_limits.md — measured limits of one machine and what they prevent
  refs/                  — third-party background papers (FAISS, product quantization)

dashboard/               — observability UI (partly simulated; see its README)
docker/Dockerfile, docker-compose.yml, k8s/ — deployment
.github/workflows/ci.yml — lint, tests, smoke tier, container build
```

`data/`, `indexes/` and `.cache/` are git-ignored — large and reconstructible.
`results/` **is** committed: it is the evidence behind the paper. See
[docs/DATA.md](docs/DATA.md).


---

## Quickstart

```bash
make setup                  # venv + editable install with dev extras
make smoke                  # verify offline (no downloads)
```

Equivalent:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

To pin the exact environment the committed results were measured in, use
`requirements.lock.txt` instead of resolving fresh: `pip install -r requirements.lock.txt`.

The manual walkthrough below shows each stage individually; `make full` runs
steps 1–5 end to end.

### 1. Get a corpus

Pulls a real BEIR benchmark corpus — real queries and relevance judgments,
not synthetic text (see `scripts/ingest_beir.py --list` for all size
options):

```bash
# Quick to try: ~5k docs, downloads and embeds in well under a minute
python scripts/ingest_beir.py --dataset scifact --out data/scifact.jsonl

# The larger evaluated scale: 171,332 docs, used by the strong-scaling study
# (scripts/run_scaling_sweep.sh) and the repeated shard sweep.
# On macOS use OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE — see docs/failures.md.
python scripts/ingest_beir.py --dataset trec-covid --out data/trec_covid.jsonl
```

The rest of this walkthrough uses `scifact` for speed — substitute
`trec-covid` (and `indexes/trec_covid/...`) once you're ready for the real
scaling run.

### 2. Build sharded indexes (parallel, with OpenMP)

```bash
# S=4 shards, IVF-Flat index, 4 FAISS OpenMP threads per shard build
python scripts/build_index.py \
  --input-jsonl data/scifact.jsonl \
  --out indexes/scifact/s4 \
  --shards 4 \
  --index-kind ivf_flat \
  --omp-threads 4
```

> **macOS note**: if this segfaults or prints `OMP: Error #15`, torch and
> `faiss-cpu`'s pip wheels are loading two separate OpenMP runtimes — a known
> issue on macOS, not specific to this project. Work around it with
> `OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE` in front of the command (or
> use Docker Compose below, which runs in a Linux container and avoids it).

### 3. Standalone benchmark (4-stage pipeline, no MPI required)

```bash
python scripts/run_bench_mpi.py \
  --index-root indexes/scifact/s4 \
  --shards 4 \
  --mpi-batch 16 \
  --merge-threads 4 \
  --use-rerank \
  --omp-threads 4
```

Output includes per-stage timing:
```
standalone (pipelined) results: q=200 shards=4 encoder=mps:0 mean_recall@10=... QPS=...
[standalone-pipelined] pipeline report:  queries=200  QPS=...  wall=...ms  seq_sum=...ms ...
  stage_avg:  encode=...ms  fanout=...ms  search=...ms  gather=...ms  merge=...ms  rerank=...ms
```
The encoder is warmed up before the timer starts, and recall against the exact index is
computed after it stops. Add `--schedule sequential` to run the same stages one batch at a
time on one thread; the pipeline speedup is `T_seq / T_pipe` between the two runs
(`seq_sum/wall` overstates it, because overlapped stages slow each other down).

### 4. MPI multi-rank (5 ranks = 1 coordinator + 4 shards)

```bash
mpirun --oversubscribe -np 5 python scripts/run_bench_mpi.py \
  --index-root indexes/scifact/s4 \
  --shards 4 \
  --mpi-batch 16 \
  --merge-threads 4 \
  --use-rerank \
  --omp-threads 4
```

With straggler timeout (recall vs p99 trade-off):
```bash
mpirun --oversubscribe -np 5 python scripts/run_bench_mpi.py \
  --index-root indexes/scifact/s4 \
  --shards 4 \
  --timeout-s 0.05
```

### 5. Shard-count sweep with per-stage table

```bash
# build indexes for s1, s2, s4 first, then:
python scripts/run_bench.py \
  --index-base indexes --dataset scifact \
  --shards-list 1,2,4 \
  --merge-threads 4 \
  --use-rerank \
  --out results/raw/scifact_bench.jsonl
```

Prints a table with columns: `Shards | Recall | p50ms | p99ms | QPS | enc_ms | srch_ms | merg_ms | rerank_ms | seq_sum_ms`.
QPS is retrieval-only (queries are encoded in bulk before the timer starts), and
`srch_ms` is summed over all shards, which this driver searches in turn. Single runs are
noisy on a heterogeneous laptop; `scripts/run_shard_sweep_repeated.sh` repeats the sweep
with alternating shard order.

### 6. Strong scaling: pure OpenMP vs pure MPI vs hybrid

```bash
# r ranks × t threads for 1 ≤ r·t ≤ 10, three index types, 5 timed passes each
bash scripts/run_scaling_sweep.sh ivf_flat 3840
bash scripts/run_scaling_sweep.sh ivf_sq8 3840
bash scripts/run_scaling_sweep.sh flat 480
make figures    # paper/figures/speedup_curves.pdf, paper/tables/scaling.tex
```

`scripts/run_scaling.py` is a two-phase distributed IVF search: every rank scores its
slice of the centroids, an `Allgather` picks the global top-`nprobe` cells, and every
rank scans those cells for its own documents. Total work and the result are identical
for every rank count, so `T(1)/T(p)` is a classical strong-scaling speedup.

### 7. Pipeline speedup against a sequential run

```bash
bash scripts/run_pipeline_speedup.sh indexes/scifact/s4 4 400 3
```

---

## Docker Compose (recommended for simulation)

Pulls the BEIR `trec-covid` corpus (~171k docs — clears this project's
`N >= 100k` scaling target) and builds indexes on first run; needs network
access once, and CPU embedding time for ~171k docs is non-trivial. Cached in
the `sharded_data`/`sharded_indexes` volumes after:

```bash
docker compose build
docker compose run --rm mpi-sim
```

Custom flags:
```bash
docker compose run --rm mpi-sim 4 --mpi-batch 16 --use-rerank --queries 200
```

Smaller/faster backup instead (real BEIR data, but only ~5k docs — downloads
and embeds in well under a minute):
```bash
docker compose run --rm -e BEIR_DATASET=scifact mpi-sim
```

---

## Kubernetes

`job-mpi-sim-emptydir.yaml` defaults to the small `scifact` corpus (no PVC —
nothing persists between runs, so it stays fast). `job-mpi-sim.yaml` defaults
to `trec-covid` (PVC-backed, so the one-time download/embed cost is paid once
and reused across retries):

```bash
kubectl apply -f k8s/namespace.yaml
kubectl apply -f k8s/job-mpi-sim-emptydir.yaml
kubectl -n sharded-faiss logs job/sharded-faiss-mpi-sim -f
```

---

## WAN / RTT Emulation

```bash
# Linux only (requires root for tc/netem)
sudo bash scripts/wan_emulation.sh apply eth0 50ms      # add 50 ms RTT
sudo bash scripts/wan_emulation.sh apply eth0 50ms 0.5% # ...and 0.5% loss
mpirun --oversubscribe -np 5 python scripts/run_bench_mpi.py ...
sudo bash scripts/wan_emulation.sh clear eth0           # remove emulation
```

Full procedure, including the per-RTT sweep that makes β identifiable:
[experiments/E04_wan_rtt.yaml](experiments/E04_wan_rtt.yaml).

To recover the RTT term (β) in the proposal's scaling law `QPS ≈ S/(α·logS + β·RTT)`,
run `scripts/run_bench.py --rtt-ms <N>` once per emulated RTT condition (0, 50, 100, ...)
so each result records what network condition it was collected under; `fit_scaling_law`
fits β automatically once the combined results span more than one RTT value — otherwise
it falls back to the 2-parameter local fit and reports β=0.

---

## Key Design Decisions

- **BM25 vs ANN**: Stage 4 (BM25) is the "algorithmically distinct task" required for true task parallelism. ANN uses dense float32 cosine distance; BM25 uses sparse term-frequency/inverse-document-frequency weights over token bags — completely different data structures, numerical operations, and memory access patterns.
- **Non-blocking straggler timeout**: uses MPI point-to-point messages only — never mixed with the collective `comm.gather()` used on the no-timeout path, since a rank calling a collective while another only does point-to-point is a mismatched call count (undefined behavior in the MPI standard, and invisible under a single-host transport, which buffers the unmatched payload rather than deadlocking). Shards send `(batch id, candidate lists)` on one tag; the coordinator polls each shard with a matched probe (`improbe`) until the deadline. A late reply is received in a later round and dropped by its batch id, and replies still owed are drained before shutdown, so no shard stays blocked. Not handled: a shard is not told its reply was dropped, and a shard that never replies (crashed) blocks shutdown.
- **Parallel merge**: `parallel_merge_topk` reduces merge complexity from `O(S·M log k)` to `O((S/T)·M log k + T log k)` using `ThreadPoolExecutor`.
- **FAISS batch search**: `batch_search_topk(index, q_matrix, k)` passes `(nq, d)` to FAISS which uses its internal OpenMP pool — intra-node data parallelism across queries within one shard.

---

## Reproducibility

| | |
|---|---|
| Verify offline, no downloads | `make smoke` |
| Re-measure on this machine | `make full` |
| Check corpora match the recorded checksums | `python scripts/verify_data.py` |
| Strong-scaling sweep (OpenMP / MPI / hybrid) | `make scaling` |
| Pipeline speedup vs sequential | `make pipeline-speedup` |
| Regenerate figures from `results/` | `make figures` |
| Build the paper | `make paper` |
| Pin the exact measured environment | `pip install -r requirements.lock.txt` |

`data/`, `indexes/` and `.cache/` are git-ignored — large and reconstructible
from `scripts/ingest_beir.py` and `scripts/build_index.py`, with checksums
recorded in [docs/DATA.md](docs/DATA.md). `results/` **is** committed: it is the
evidence behind the paper, and `tests/test_results_integrity.py` asserts the
committed derived values still reproduce from the committed raw ones.

Figures and tables contain no hardcoded numbers — `paper/gen_assets.py` reads
`results/raw/` at build time, emits `paper/figures/*.pdf` and
`paper/tables/*.tex`, and writes `paper/figures/figures.manifest.json`
recording exactly which measurements went into each asset. `paper/main.tex`
pulls the tables in with `\input{tables/...}` (e.g. `tables/scaling.tex`).

## Citing

See [CITATION.cff](CITATION.cff). Licensed MIT ([LICENSE](LICENSE)); BEIR
datasets carry their own terms, see [docs/DATA.md](docs/DATA.md#licensing).
