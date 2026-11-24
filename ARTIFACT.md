# Artifact Description

This document is for someone evaluating the artifact rather than developing on
it. It states what the artifact claims, how to check each claim, what it costs
to run, and — explicitly — what it does *not* establish.

Companion documents: [README.md](README.md) for the system itself,
[docs/DATA.md](docs/DATA.md) for corpus provenance, [experiments/](experiments/)
for machine-readable experiment specifications.

---

## 1. Summary

An MPI-sharded FAISS retrieval system for RAG. A corpus is hash-partitioned
across `S` shards searched in parallel by MPI ranks; a coordinator overlaps four
algorithmically distinct stages — transformer encoding, ANN search, heap-based
top-k merge, and BM25 lexical reranking — across successive query micro-batches;
FAISS's OpenMP pool provides thread parallelism inside each shard. A separate
strong-scaling kernel (two-phase distributed IVF) measures speedup for pure OpenMP,
pure MPI and hybrid MPI+OpenMP on 1–10 processing elements.

| | |
|---|---|
| Language | Python 3.10+ |
| Key dependencies | FAISS (CPU), Open MPI via mpi4py, sentence-transformers, NumPy |
| Hardware | Any x86-64 or arm64 CPU; no cluster needed. Measured on an Apple M4 (4P+6E cores, 16 GB), where sentence-transformers runs the encoder on the GPU (MPS). |
| Corpora | BEIR `scifact` (5,183 docs) and `trec-covid` (171,332 docs), both evaluated, downloaded on demand |
| License | MIT ([LICENSE](LICENSE)) |
| Citation | [CITATION.cff](CITATION.cff) |

## 2. Two tiers of reproduction

The tiers exist because the two kinds of claim have genuinely different
reproducibility properties, and conflating them would overstate the artifact.

| | **Smoke** | **Full** |
|---|---|---|
| Command | `make smoke` | `make full` |
| Time | under a minute | 20 min (scifact) to several hours (trec-covid) |
| Network | none | first run downloads a corpus and an embedding model |
| Verifies | correctness claims, results/paper consistency | measured latency, throughput, overlap |
| Runs in CI | yes | no |
| Machine-dependent | no | **yes** — absolute numbers will differ |

**A reviewer with limited time should run the smoke tier.** It proves the
correctness properties the design rests on and confirms that the numbers in the
paper are the numbers in `results/`. It requires no network access.

The full tier re-measures on your hardware. Absolute QPS and latency **will not
match** the committed values — those were collected on an Apple-silicon laptop.
What should reproduce is the shape: recall at or above the 0.92 target across
shard counts; identical results from the scaling kernel at every p; speedup curves
whose ordering (compute-dense index above uncompressed vectors) and saturation follow
the machine's memory bandwidth; and a pipeline speedup that stays below
Σ stage / max stage. Absolute speedups depend on the core count, core types and
memory bandwidth of the machine.

## 3. Getting started

```bash
git clone <repository-url> && cd Sharded-FAISS-Retrieval-for-Scalable-Retrieval-Augmented-Generation
make setup     # creates .venv, installs the package with dev extras
make smoke     # verify — no network needed
```

Container route (Linux + Open MPI preinstalled, avoids the macOS OpenMP clash):

```bash
docker compose build
docker compose run --rm mpi-sim 4      # full tier, trec-covid
docker compose run --rm -e BEIR_DATASET=scifact mpi-sim
```

The image runs the test suite during `docker build`, so a successful build is
itself evidence the packaged artifact is self-consistent.

## 4. Claims and how to check them

Each row maps a claim to the experiment specification that defines it and the
command that checks it. Full specifications, including expected outcomes, are in
[experiments/](experiments/).

| # | Claim | Spec | Check | Tier |
|---|---|---|---|---|
| C1 | Sharding is lossless: sharded top-k == unsharded top-k for exact indexes with `M >= k` | [E01](experiments/E01_correctness.yaml) | `pytest tests/test_sharded_equivalence.py` | smoke |
| C2 | Recall stays at or above the 0.92 target as `S` grows; QPS follows `S/(α·logS + β·RTT + γ)` | [E02](experiments/E02_shard_scaling.yaml) | `make full` | full |
| C3 | Pipelining the four stages speeds up the serving path by at most Σ/max (1.12× here); measured 1.06× standalone against a sequential run | [E03](experiments/E03_task_parallel_overlap.yaml) | `make pipeline-speedup` | full |
| C4 | β becomes identifiable once runs span multiple RTT conditions | [E04](experiments/E04_wan_rtt.yaml) | Linux + `tc/netem` | full |
| C5 | A straggler timeout trades recall for bounded p99 | [E05](experiments/E05_straggler_timeout.yaml) | `mpirun ... --timeout-s` | full |
| C6 | The recall/latency/footprint trade-off across index families holds under sharding | [E06](experiments/E06_index_ablation.yaml) | `make full` | full |
| C7 | BM25 is genuinely distinct work, not padding | [E07](experiments/E07_rerank_ablation.yaml) | `pytest tests/test_bm25.py` | smoke |
| C8 | With shards searched in turn on one core, partitioning lowers throughput at both corpus scales | [E08](experiments/E08_corpus_scale.yaml) | `bash scripts/run_shard_sweep_repeated.sh 3` | full |
| C9 | The two-phase kernel returns the sequential result for every p; IVF-SQ8 reaches 5.3× (OpenMP) / 5.2× (hybrid) / 3.6× (MPI) at p=10, uncompressed vectors ≤ 2.4× | [E09](experiments/E09_strong_scaling.yaml) | `make scaling` | full |
| C10 | All processes share one memory system: 64 GB/s from one, 73 GB/s from 2–4, ~111 GB/s peak | [E10](experiments/E10_memory_bandwidth.yaml) | `scripts/probe_bandwidth.py` under `mpirun` | full |

Supporting the whole set: `tests/test_results_integrity.py` re-fits the scaling
law from `results/raw/` and asserts it reproduces the committed coefficients in
`results/processed/`. If that test fails, the committed derived values were
produced by code that no longer exists in this repository.

## 5. What is in the repository

```
src/sharded_faiss/   the system, organised by pipeline stage
scripts/             runnable drivers (ingest, build, benchmark, reproduce)
tests/               offline pytest suite — the smoke tier
experiments/         one YAML per claim: command, expectation, paper reference
results/raw/         measurements as emitted by the benchmark drivers
results/processed/   values derived from raw (fitted scaling-law coefficients)
paper/               LaTeX sources, bibliography, generated figures and tables
docs/                design notes, codebase walkthrough, data provenance
dashboard/           observability UI (partly simulated — see dashboard/README.md)
docker/, k8s/        container and cluster deployment
```

`data/` and `indexes/` are **not** committed: they are large and fully
reconstructible. Their provenance and expected shapes are recorded in
[docs/DATA.md](docs/DATA.md).

## 6. Limitations

Stated plainly, because an artifact that hides these is harder to trust than one
that does not:

- **Single-machine measurements.** Every committed number comes from MPI ranks
  on one host. Memory bandwidth, the GPU and the cores are shared by all ranks,
  which bounds the measured speedups; multi-node scaling and network costs are
  not measured. The measured limits and what they prevent are in
  [docs/single_machine_limits.md](docs/single_machine_limits.md).
- **Heterogeneous, unpinned cores.** 4 performance + 6 efficiency cores, and
  macOS cannot bind threads, so every speedup curve changes slope at p = 5 and
  single runs are unreliable.
- **Repetitions.** Strong-scaling configurations: median of 5 timed passes after
  a warm-up; pipeline and repeated shard-sweep cells: median of 3 runs. The
  transport comparison and the older `results/raw/*_bench.jsonl` sweeps are single
  runs. The single-run `trec_covid_bench.jsonl` gain at S = 2 is not reproduced by
  the repeated sweep and is withdrawn; `overlap_runs.json` and
  `pipeline_stages.json` are superseded (notes inside each file).
- **Corpus size.** Corpora beyond 171,332 documents were not attempted; the
  offline build materialises the whole corpus in memory (`docs/failures.md`).
- **QPS is measured against a warm, in-process pipeline**, not a served endpoint
  with connection handling or admission control.
- **The straggler-timeout path does not handle failed shards.** Late replies are
  received and dropped by batch id, but a shard is never told its result was
  dropped, and a shard that never replies blocks shutdown (E05).
- **The dashboard's live telemetry is simulated.** There is no standing service
  to poll; only its shard-footprint and QPS-vs-shards panels read real data. The
  UI labels every simulated chart. See `dashboard/README.md`.
- **β is 0.0 in the committed fit**, by construction — the sweep spans one RTT
  condition, in which β is collinear with the intercept. This is a property of
  the data, not a fitted finding.

## 7. Known environment issues

**macOS: `OMP: Error #15` or a segfault during index build.** The pip wheels for
`torch` and `faiss-cpu` each bundle their own OpenMP runtime. This is a known
packaging conflict, not specific to this project. Work around it with:

```bash
OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE python scripts/build_index.py ...
```

`make` targets apply this guard automatically on Darwin. The container route
avoids it entirely.

**`mpirun` reports not enough slots.** The topology needs `S+1` ranks (one
coordinator plus `S` shards), typically more than the physical core count. Pass
`--oversubscribe`.

**Hugging Face rate limiting during the first embed.** Set `HF_TOKEN` in the
environment.

## 8. Reusing this beyond the paper

The package installs cleanly (`pip install -e .`) and its parts are usable
independently: `merge_topk`/`parallel_merge_topk` implement a standalone
distributed top-k reduction, `BM25Index` is a dependency-free lexical reranker,
and `MpiTopology` encodes the coordinator/shard role split. `scripts/ingest_beir.py`
converts any BEIR dataset to a plain `{"id", "text"}` JSONL corpus, which is
useful well outside this project.
