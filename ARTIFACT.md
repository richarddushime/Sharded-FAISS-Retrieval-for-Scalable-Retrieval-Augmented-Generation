# Artifact Description

For someone evaluating the artifact: what it claims, how to check each claim, and what it
does not establish. How to install and run it is in the [README](README.md).

| | |
|---|---|
| System | MPI-sharded FAISS retrieval for RAG: a four-stage task-parallel pipeline over MPI shard ranks with OpenMP inside each rank, plus a two-phase distributed IVF kernel for strong scaling |
| Language | Python 3.10+ |
| Dependencies | FAISS (CPU), Open MPI via mpi4py, sentence-transformers, NumPy |
| Hardware | Any x86-64 or arm64 CPU; no cluster needed. Measured on an Apple M4 (4P + 6E cores, 16 GB), encoder on its GPU |
| Corpora | BEIR scifact (5,183 docs) and trec-covid (171,332 docs), downloaded on demand ([DATA.md](docs/DATA.md)) |

## Two tiers

| | `make smoke` | `make full` |
|---|---|---|
| Time | under a minute | 20 min (scifact) to several hours (trec-covid) |
| Network | none | downloads a corpus and the embedding model once |
| Verifies | correctness claims; committed results reproduce their derived values | latency, throughput, speedup |
| Machine-dependent | no | yes |

**With limited time, run the smoke tier.** The full tier's absolute numbers will differ from
the committed ones; what should reproduce is the shape: recall ≥ 0.92 across shard counts,
identical results from the scaling kernel at every p, compute-dense indexes scaling above
bandwidth-bound ones, and a pipeline speedup below Σ stage / max stage. Docker
(`docker compose run --rm mpi-sim`) runs the full tier in Linux and avoids the macOS OpenMP
clash; its build runs the test suite.

## Claims

Each claim has a specification in [experiments/](experiments/) with commands and expected
outcomes.

| # | Claim | Spec | Check | Tier |
|---|---|---|---|---|
| C1 | Sharding is lossless: sharded top-k == unsharded top-k for exact indexes with `M ≥ k` | [E01](experiments/E01_correctness.yaml) | `pytest tests/test_sharded_equivalence.py` | smoke |
| C2 | Recall stays at or above 0.92 as S grows | [E02](experiments/E02_shard_scaling.yaml) | `make full` | full |
| C3 | Pipelining the four stages speeds up serving by at most Σ/max (1.12× on the M4); measured 1.06× standalone, 0.97× under MPI | [E03](experiments/E03_task_parallel_overlap.yaml) | `make pipeline-speedup` | full |
| C4 | β becomes identifiable once runs span several RTT conditions | [E04](experiments/E04_wan_rtt.yaml) | Linux + `tc/netem` | full |
| C5 | A straggler timeout trades recall for bounded p99 (implemented, not yet measured) | [E05](experiments/E05_straggler_timeout.yaml) | `mpirun … --timeout-s` | full |
| C6 | The recall/latency/footprint trade-off across index families holds under sharding | [E06](experiments/E06_index_ablation.yaml) | `make full` | full |
| C7 | BM25 reranking does work of its own: it changes the final ranking and has a measurable stage cost | [E07](experiments/E07_rerank_ablation.yaml) | `pytest tests/test_bm25.py` | smoke |
| C8 | With shards searched in turn on one core, partitioning lowers throughput at both corpus scales | [E08](experiments/E08_corpus_scale.yaml) | `bash scripts/run_shard_sweep_repeated.sh 3` | full |
| C9 | The two-phase kernel returns the sequential result for every p; IVF-SQ8 reaches 5.3× (OpenMP) / 5.1× (hybrid) / 3.6× (MPI) at p = 10, uncompressed vectors ≤ 2.4× | [E09](experiments/E09_strong_scaling.yaml) | `make scaling` | full |
| C10 | All processes share one memory system: 64 GB/s from one, 73 GB/s from 2–4, ~111 GB/s peak | [E10](experiments/E10_memory_bandwidth.yaml) | `scripts/probe_bandwidth.py` under `mpirun` | full |

`tests/test_results_integrity.py` re-fits the scaling law from `results/raw/` and checks the
committed fits and figure manifest still match.

## Limitations

- **One machine.** Every number comes from MPI ranks on one host sharing memory bandwidth,
  cores and one GPU, which bounds the speedups. Multi-node scaling and network costs are not
  measured ([single_machine_limits.md](docs/single_machine_limits.md); routes to a multi-node
  run in [docker/README.multinode.md](docker/README.multinode.md#running-on-several-hosts)).
- **Heterogeneous, unpinned cores.** macOS cannot bind threads; every speedup curve changes
  slope at p = 5, and single runs are unreliable.
- **Repetitions.** Strong scaling: median of 5 passes after a warm-up; pipeline and repeated
  shard sweep: median of 3 runs; the transport comparison is a single run. An earlier
  single-run sweep showed a 35% gain at S = 2 on trec-covid that the repeated sweep does not
  reproduce; it is withdrawn.
- **Confounded recall sweep.** Recall rises with S because `nprobe` is fixed while `nlist`
  shrinks and the candidate pool grows; no recall-versus-S effect is claimed.
- **β = 0 in every committed fit**, because all runs share one RTT condition.
- **BM25 lives on the coordinator.** Its index grows with N, not N/S, so at large N it, not the
  shards, bounds coordinator memory. The offline build also holds the whole corpus in memory;
  nothing beyond 171,332 documents was attempted.
- **Straggler path.** A shard is never told its reply was dropped, and a shard that never
  replies blocks shutdown.
- **Workload.** One client driver, warm in-process pipeline: no served endpoint, no concurrent
  clients, no comparison against a managed vector database.
- **The dashboard's live telemetry is simulated**; only its shard-sweep and footprint panels
  read real data ([dashboard/README.md](dashboard/README.md)).

## Known environment issues

| Symptom | Fix |
|---|---|
| macOS: `OMP: Error #15`, segfault or a hung build | `OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE` (both); `make` targets set the guard ([failures.md](docs/failures.md) F2, F4) |
| `mpirun`: not enough slots | `--oversubscribe` (S + 1 ranks are needed) |
| Slow or rate-limited model download | `HF_TOKEN`, then `HF_HUB_OFFLINE=1` once cached |

## Reuse

The package installs with `pip install -e .`. `merge_topk` / `parallel_merge_topk` are a
standalone distributed top-k reduction, `BM25Index` a dependency-free lexical reranker, and
`scripts/ingest_beir.py` converts any BEIR dataset to `{"id", "text"}` JSONL.
