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
make full      # re-measure on this machine (downloads a BEIR corpus)
```

**Evaluating this as a research artifact?** Start with
**[ARTIFACT.md](ARTIFACT.md)** — claims, how to check each one, cost, and
limitations. Supporting documents: [experiments/](experiments/) (one spec per
claim), [docs/DATA.md](docs/DATA.md) (corpus provenance and checksums),
[tests/](tests/) (the offline verification tier), [paper/](paper/) (LaTeX
sources and generated figures).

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
  ingest_beir.py         — pull a real BEIR corpus (scifact = quick/small,
                           trec-covid = clears the N>=100k scaling target)
  build_index.py         — embed + build per-shard indexes (parallel build)
  build_indexes_sweep.py — build a whole shard-count sweep in one call
  run_bench_single.py    — single-node FAISS baseline
  run_bench_mpi.py       — 4-stage pipeline benchmark (standalone + MPI)
  run_bench.py           — multi-shard sweep with per-stage timing table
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
make smoke                  # verify offline (no downloads) — do this first
```

Equivalent by hand:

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

# The real scaling target: ~171k docs, clears this project's N>=100k bar
# (bigger download; CPU embedding time for ~171k docs is non-trivial)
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

Prints a table with columns: `Shards | Recall | p50ms | p99ms | QPS | enc_ms | srch_ms | merg_ms | rerank_ms | seq_sum_ms`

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

- **BM25 vs ANN**: Stage 4 (BM25) is the "algorithmically distinct task" required for true task parallelism. ANN uses dense float32 cosine distance; BM25 uses sparse integer TF×IDF — completely different data structures, numerical operations, and memory access patterns.
- **Non-blocking straggler timeout**: uses MPI `irecv`/`isend` point-to-point only — never mixed with the collective `comm.gather()` used on the no-timeout path, since a rank calling a collective while another only does point-to-point is a mismatched call count (undefined behavior in the MPI standard, and a real bug we found and fixed during review). Coordinator polls with `Request.test()` until deadline, then cancels. Correct for shared-memory MPI; a real WAN deployment still needs an ACK handshake so a cancelled shard learns its result was dropped.
- **Parallel merge**: `parallel_merge_topk` reduces merge complexity from `O(S·M log k)` to `O((S/T)·M log k + T log k)` using `ThreadPoolExecutor`.
- **FAISS batch search**: `batch_search_topk(index, q_matrix, k)` passes `(nq, d)` to FAISS which uses its internal OpenMP pool — intra-node data parallelism across queries within one shard.

---

## Reproducibility

| | |
|---|---|
| Verify offline, no downloads | `make smoke` |
| Re-measure on this machine | `make full` |
| Check corpora match the recorded checksums | `python scripts/verify_data.py` |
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
pulls the overlap table in with `\input{tables/overlap.tex}`.

## Citing

See [CITATION.cff](CITATION.cff). Licensed MIT ([LICENSE](LICENSE)); BEIR
datasets carry their own terms, see [docs/DATA.md](docs/DATA.md#licensing).
