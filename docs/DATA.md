# Data and results

`data/` and `indexes/` are not committed (≈400 MB and ≈270 MB); the scripts rebuild them.
`results/` is committed. Check local corpora with `python scripts/verify_data.py`, which
compares them against [`data_manifest.json`](data_manifest.json) and exits non-zero on a
mismatch.

## Corpora

All corpora come from the public BEIR mirror
(`https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{name}.zip`), chosen
because BEIR ships real queries and relevance judgments. `scripts/ingest_beir.py` converts a
dataset into JSONL `{"id": int, "text": str}` plus queries, qrels and an `id_map.json` back to
BEIR's string ids (`--list` shows the available datasets).

| Corpus | Command | Used for |
|---|---|---|
| scifact, 5,183 docs | `python scripts/ingest_beir.py --dataset scifact --out data/scifact.jsonl` | First runs, the pipeline-speedup study, the shard sweep |
| trec-covid, 171,332 docs | `python scripts/ingest_beir.py --dataset trec-covid --out data/trec_covid.jsonl` | Strong and weak scaling, the shard sweep |

`--max-docs N --shuffle --seed S` takes a seeded random sample (BEIR archives are not randomly
ordered, so never the first N).

| File | Lines | Bytes |
|---|---:|---:|
| `data/scifact.jsonl` | 5,183 | 7,907,580 |
| `data/scifact_queries.jsonl` | 300 | 34,203 |
| `data/scifact_qrels_test.tsv` | 340 | 3,551 |
| `data/trec_covid.jsonl` | 171,332 | 196,415,233 |
| `data/trec_covid_queries.jsonl` | 50 | 4,602 |
| `data/trec_covid_qrels_test.tsv` | 66,337 | 748,858 |

SHA-256 digests are in `data_manifest.json` (recorded 2026-09-03). A mismatch usually means a
newer BEIR release, a different sample, or a truncated download.

## Indexes

`indexes/<dataset>/s<S>/` holds `build_config.json` and one `shard_NNNN/` per shard with
`vectors.npy`, `ids.npy`, `meta.jsonl`, `faiss.index` and `index_config.json`. Embeddings are
`sentence-transformers/all-MiniLM-L6-v2` (384-d, normalised, so inner product = cosine),
cached under `.cache/huggingface`. Documents go to shard `id mod S`. If the trec-covid
`vectors.npy` is missing, `scripts/recover_trec_covid_vectors.py` rebuilds it exactly from the
IVF-Flat shards in `indexes/trec_covid_scaling/`; re-embedding would not match the cached
quantizer and ground truth.

Index checksums are not recorded: FAISS index bytes depend on BLAS, thread count and
floating-point order. The reproducible property is behavioural, asserted by
`scripts/check_shard_correctness.py` and `tests/test_sharded_equivalence.py`.

## Results

`results/raw/` holds measurements as the drivers wrote them; `results/processed/` holds values
derived from them, and `tests/test_results_integrity.py` checks they still reproduce.

| File | Produced by | Contents |
|---|---|---|
| `scaling_{ivf_flat,ivf_sq8,flat}.jsonl` | `scripts/run_scaling_sweep.sh` | Strong scaling, r ranks × t threads, 5 timed passes per row |
| `weak_scaling_{ivf_flat,ivf_sq8}.jsonl` | `scripts/run_weak_scaling.sh` | Weak scaling, 480 queries per processing element |
| `scaling_ivf_flat_independent_shards.jsonl` | earlier `run_scaling.py` design | Independent per-shard quantizers; evidence for the recall loss that ruled the design out |
| `bandwidth_probe.jsonl`, `compute_probe.json` | `scripts/probe_bandwidth.py`, `scripts/probe_compute.py` | Memory bandwidth vs processes; compute ceilings for the roofline |
| `pipeline_speedup.jsonl` | `scripts/run_pipeline_speedup.sh` | Sequential vs pipelined, standalone and MPI, 3 runs each |
| `encoder_scaling.jsonl`, `pipeline_encoders.jsonl` | `scripts/run_encoder_scaling.py`, `scripts/run_pipeline_encoders.sh` | Encoder replicas, alone and inside the MPI pipeline |
| `shard_sweep_repeated.jsonl` | `scripts/run_shard_sweep_repeated.sh` | Both corpora, S = 1, 2, 4, 3 runs in alternating order |
| `docker/scaling_docker_ivf_flat.jsonl`, `transport_comparison.json` | `scripts/run_scaling_docker.sh`, `docker compose` + `scripts/run_multinode.sh` | One rank per container (TCP) vs one container (shared memory) |
| `profiling_baseline_s4.jsonl` | `scripts/run_bench.py` | Unprofiled baseline for the profiling overhead |
| `probe_confound.json` | build configs + `run_bench.py` defaults | Parameters behind the recall confound of the shard sweep |

`results/processed/shard_sweep_repeated_{scifact,trec_covid}.fit.json` are the scaling-law fits
to the median QPS per shard count, written by `scripts/fit_shard_sweep.py` with their source,
medians and R². `make full` also writes a single-run sweep `<corpus>_bench.jsonl` and its fit;
none is committed.

## Licensing

BEIR datasets carry their own licenses and citation requirements, which this repository's MIT
license does not replace. Check the BEIR project before redistributing a corpus, and cite the
dataset authors alongside `thakur2021beir` (`paper/references.bib`).
