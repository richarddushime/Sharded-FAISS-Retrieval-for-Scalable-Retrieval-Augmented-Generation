# Sharded FAISS Retrieval for Scalable Retrieval-Augmented Generation

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)

> **Start here:** [Sharding vector search for RAG: what actually gets faster?](https://medium.com/@richarddushime/sharding-vector-search-for-rag-what-actually-gets-faster-fd44d8138a7e?sharedUserId=richarddushime)
> on Medium explains the project and its findings without the code.

**Course**: High Performance Computing — Università degli Studi di Messina  
**Author**: Dushime Mudahera Richard  
**Supervisor**: Prof. Salvatore Distefano

---

Horizontally sharded FAISS vector retrieval for RAG. FAISS (Facebook AI Similarity Search)
returns, for a query vector, the k most similar of N stored vectors. The query path
(encode → IVF search → merge → BM25 rerank) is parallelised at three nested levels:

| Level | Kind | What runs in parallel |
|---|---|---|
| 1 | Task ∥ | The four stages, pipelined over successive query micro-batches (coordinator threads) |
| 2 | Data ∥, inter-process | The same search on disjoint corpus partitions (MPI ranks) |
| 3 | Data ∥, intra-process | The queries of one micro-batch (OpenMP threads inside FAISS) |

```bash
make setup     # create .venv and install with dev extras
make smoke     # verify offline: tests + results consistency, under a minute
make full      # re-measure on your machine (downloads a BEIR corpus)
```

## Results

Strong scaling of the retrieval kernel on trec-covid (N = 171,332), one Apple M4
(4 performance + 6 efficiency cores), speedup T(1)/T(p) at p = 10:

| Index | Pure OpenMP | Hybrid (2 ranks × 5 threads) | Pure MPI |
|---|---|---|---|
| IVF-SQ8 (compute-dense) | 5.28× | 5.15× | 3.64× |
| IVF-Flat | 2.40× | 2.26× | 1.23× |
| Flat (exact) | 2.22× | 1.56× | 1.51× |

- Uncompressed vectors are memory-bandwidth-bound: one core already draws 64 of the
  73 GB/s the performance cores share.
- End to end, the GPU encoder is 89% of query time, so the pipeline is bounded at 1.12× and
  measures 1.06×. Two extra CPU encoder ranks raise throughput 1.39×.
- What one machine cannot show is in [docs/single_machine_limits.md](docs/single_machine_limits.md).

## Documentation

| Document | Read it for |
|---|---|
| [ARTIFACT.md](ARTIFACT.md) | Claims, how to check each one, limitations |
| [docs/implementation.md](docs/implementation.md) | How the code works: parallelism levels, MPI protocol, scaling kernel, measurement rules |
| [notebooks/](notebooks/) | The query path step by step on a nine-document toy corpus |
| [docs/DATA.md](docs/DATA.md) | Corpora, checksums, and what each results file holds |
| [docs/single_machine_limits.md](docs/single_machine_limits.md) | Measured limits of one machine |
| [docs/failures.md](docs/failures.md) | Build and runtime problems and their fixes |
| [experiments/](experiments/), [tests/](tests/) | One spec per claim; the offline test tier |
| [paper/](paper/) | The report (`make paper`) |
| [dashboard/](dashboard/), [profiling/](profiling/) | Observability UI; cProfile analysis |

## Running it

On macOS, prefix commands that load both torch and FAISS with
`OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE` ([why](docs/failures.md)); Docker avoids it.

```bash
# 1. Corpus: scifact (5,183 docs, quick) or trec-covid (171,332 docs)
python scripts/ingest_beir.py --dataset scifact --out data/scifact.jsonl

# 2. Build 4 IVF-Flat shards
python scripts/build_index.py --input-jsonl data/scifact.jsonl \
  --out indexes/scifact/s4 --shards 4 --index-kind ivf_flat --omp-threads 4

# 3. Serving pipeline in one process (add --schedule sequential for the baseline)
python scripts/run_bench_mpi.py --index-root indexes/scifact/s4 --shards 4 --use-rerank

# 4. The same under MPI: 1 coordinator + 4 shard ranks (add --timeout-s 0.05 for the
#    straggler path)
mpirun --oversubscribe -np 5 python scripts/run_bench_mpi.py \
  --index-root indexes/scifact/s4 --shards 4 --use-rerank
```

| Measurement | Command |
|---|---|
| Strong scaling, OpenMP / MPI / hybrid | `make scaling` (needs `indexes/trec_covid/s1`) |
| Pipeline vs sequential | `make pipeline-speedup` |
| Repeated shard sweep and its fit | `bash scripts/run_shard_sweep_repeated.sh 3 && python scripts/fit_shard_sweep.py` |
| Corpus checksums | `python scripts/verify_data.py` |
| Figures and paper | `make figures`, `make paper` |
| Exact measured environment | `pip install -r requirements.lock.txt` |

**Docker** (Linux + Open MPI; trec-covid by default, cached in volumes after the first run):
`docker compose build && docker compose run --rm mpi-sim`, or
`-e BEIR_DATASET=scifact` for the small corpus. **WAN emulation**:
`scripts/wan_emulation.sh`, procedure in [experiments/E04_wan_rtt.yaml](experiments/E04_wan_rtt.yaml).

`results/` is committed as the evidence behind the paper.

## Links

| | |
|---|---|
| Background | [The Faiss library](https://arxiv.org/abs/2401.08281) (Douze et al., 2024); [Product Quantization for Nearest Neighbor Search](https://doi.org/10.1109/TPAMI.2010.57) (Jégou et al., 2011) |
| Embedding model | [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) |
| Corpora | [BeIR/scifact](https://huggingface.co/datasets/BeIR/scifact), [BeIR/trec-covid](https://huggingface.co/datasets/BeIR/trec-covid) on Hugging Face; `scripts/ingest_beir.py` downloads them from the BEIR mirror ([docs/DATA.md](docs/DATA.md)) |

## Citing

See [CITATION.cff](CITATION.cff). Licensed MIT ([LICENSE](LICENSE)); BEIR datasets carry their
own terms ([docs/DATA.md](docs/DATA.md#licensing)).

Thank you. If this is useful, leave a star.
