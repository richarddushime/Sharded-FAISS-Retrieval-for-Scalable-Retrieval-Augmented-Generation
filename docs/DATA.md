# Data provenance

Neither `data/` nor `indexes/` is committed. Both are large (≈400 MB and
≈270 MB as currently built) and both are fully reconstructible from the scripts
in this repository. What is committed instead is enough to prove you rebuilt the
same thing: exact commands, checksums, and expected shapes.

Machine-readable form: [`data_manifest.json`](data_manifest.json).
Check what you have: `python scripts/verify_data.py`.

---

## Source

All corpora come from the standard public BEIR mirror — the same host the
official `beir` package's `util.download_and_unzip()` uses:

```
https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{name}.zip
```

BEIR rather than a scraped or synthetic corpus, because it ships real queries
and human relevance judgments alongside the documents. That means recall can
eventually be validated against genuine relevance, not only against this
project's own exact-vs-sharded self-consistency check. It is also the benchmark
family already cited in the paper's related work (`thakur2021beir`).

`scripts/ingest_beir.py` converts a BEIR dataset into this project's corpus
format: JSONL of `{"id": int, "text": str}`, consumable directly by
`scripts/build_index.py`. It also writes the queries, the qrels, and an
`id_map.json` recording the BEIR string doc-id each integer id came from —
without that map, results cannot be traced back to BEIR documents.

`python scripts/ingest_beir.py --list` shows the available datasets and sizes.

## Corpora used

### `scifact` — the fast path

```bash
python scripts/ingest_beir.py --dataset scifact --out data/scifact.jsonl
```

5,183 documents. Downloads and embeds in well under a minute, which makes it the
right choice for a first run, for CI-adjacent checks, and for every example in
the README. It is **below** this project's own N ≥ 100k scaling target, and too
small for IVF/HNSW recall to degrade the way it would at scale — the committed
sweep in `results/raw/scifact_bench.jsonl` should be read with that in mind.

### `trec-covid` — the scaling target

```bash
# Capped sample, as used for the committed overlap measurements:
python scripts/ingest_beir.py --dataset trec-covid --out data/trec_covid.jsonl \
    --max-docs 50000 --shuffle --seed 123

# Uncapped (~171k docs), which clears the N >= 100k target:
python scripts/ingest_beir.py --dataset trec-covid --out data/trec_covid.jsonl
```

The `--shuffle` sample is seeded, so the same `--seed` over the same BEIR release
reproduces the same bytes — that is what makes the 50k checksum in the manifest
meaningful. Take a shuffled sample rather than the first N documents: BEIR
archives are not randomly ordered, so head-truncation would bias the corpus
toward whatever the ordering happens to correlate with.

The uncapped run's checksum is **not** recorded: it has not been built here, and
recording a checksum for a file nobody produced would be fabrication.

## Checksums

| File | Lines | Bytes | Role |
|---|---:|---:|---|
| `data/scifact.jsonl` | 5,183 | 7,907,580 | corpus |
| `data/scifact_queries.jsonl` | 300 | 34,203 | queries |
| `data/scifact_qrels_test.tsv` | 340 | 3,551 | relevance judgments |
| `data/trec_covid.jsonl` | 50,000 | 56,368,877 | corpus (capped sample) |
| `data/trec_covid_queries.jsonl` | 50 | 4,602 | queries |
| `data/trec_covid_qrels_test.tsv` | 8,495 | 88,008 | relevance judgments |

SHA-256 digests are in [`data_manifest.json`](data_manifest.json); recorded
2026-09-03. `scripts/verify_data.py` compares them and exits non-zero on a
mismatch, so it can be chained ahead of a benchmark run.

A mismatch normally means one of: a newer BEIR release, a different
`--max-docs`/`--seed`, or a truncated download.

## Derived artifacts

### Indexes

```bash
python scripts/build_index.py --input-jsonl data/scifact.jsonl \
    --out indexes/scifact/s4 --shards 4 --index-kind ivf_flat --omp-threads 4
```

Each `indexes/<dataset>/s<S>/` holds `build_config.json` plus one
`shard_NNNN/` per shard, each containing `vectors.npy`, `ids.npy`,
`meta.jsonl`, the FAISS `index` file, and an `index_config.json` sidecar that
makes the shard self-describing.

Embeddings come from `sentence-transformers/all-MiniLM-L6-v2` (384-dimensional,
normalised, so inner product is cosine similarity). The model is downloaded from
Hugging Face on first use and cached under `.cache/huggingface`; set `HF_TOKEN`
if you hit rate limits.

Index checksums are deliberately **not** recorded. FAISS index bytes depend on
the BLAS implementation, thread count, and training-time floating-point
ordering, so they are not reproducible across machines even when the inputs are
identical. The reproducible property is behavioural, and that is what
`scripts/check_shard_correctness.py` and `tests/test_sharded_equivalence.py`
assert.

Assignment of documents to shards is `hash_partition` — `id % shard_count` —
which is a pure function of the document id. The same corpus therefore yields
the same partition on every machine and every run, which is what makes a
sharded result comparable to an unsharded baseline at all.

### Results

`results/raw/` holds measurements exactly as the benchmark drivers emitted them;
`results/processed/` holds values derived from those (currently the fitted
scaling-law coefficients). Both are committed, and
`tests/test_results_integrity.py` asserts the derived values still reproduce
from the raw ones. See [ARTIFACT.md](../ARTIFACT.md) for how these back the
paper's claims.

## Licensing

BEIR datasets carry their own per-dataset licenses and citation requirements,
which are **not** superseded by this repository's MIT license. Consult the BEIR
project before redistributing any corpus, and cite the original dataset authors
alongside `thakur2021beir` (see `paper/references.bib`).
