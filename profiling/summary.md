# Profiling Summary

All figures from `profiling/results/hotspots.json` and the `pstats` files beside
it. Percentages are of **profiled CPU self time**, not of wall-clock latency;
see *Limitations*.

## Configuration

BEIR `scifact` (N = 5,183), 200 queries, k = 10, M = 50, IVF-Flat, `nprobe` 16,
merge threads 4, BM25 on, `OMP_NUM_THREADS=1`, standalone pipeline, S ∈ {1,2,4}.
Deterministic `cProfile`; startup, import and model-hub I/O excluded.

## Per-stage share of self time

| Pipeline stage | S=1 | S=2 | S=4 |
|---|---:|---:|---:|
| Stage 1 — encode (transformer) | 71.8% | 71.6% | 71.4% |
| Stage 2 — FAISS search | 2.9% | 3.0% | 3.9% |
| Stage 3 — top-k merge | 0.0% | 0.0% | 0.0% |
| Stage 4 — BM25 rerank | 19.1% | 20.6% | 20.3% |
| I/O and setup | 1.6% | 1.6% | 1.6% |
| unattributed | 4.5% | 3.2% | 2.9% |

## Top hotspots (S = 4)

| Function | Stage | Incl. | Self | Calls |
|---|---|---:|---:|---:|
| `bench_sharded_standalone` (root) | — | 100.0% | 0.4% | 1 |
| `Encoder.encode_texts` | 1 | 66.8% | 0.0% | 1 |
| `torch.TensorBase.cpu` | 1 | 49.9% | **49.9%** | 4 |
| `BM25Index.rerank` | 4 | 14.8% | 0.1% | 200 |
| `BM25Index._score_doc` | 4 | 14.5% | **8.1%** | 2,000 |
| `BM25Index.build` | 4 | 11.7% | 5.9% | 1 |
| `re.Pattern.findall` | 4 | 5.3% | **5.3%** | 5,385 |
| `search_topk` | 2 | 2.3% | 0.1% | 1,000 |
| `parallel_merge_topk` | 3 | 0.7% | 0.0% | 200 |
| `recall_at_k` | eval | 0.03% | 0.03% | 200 |

## Findings

**1. Encoding dominates, confirming the wall-clock result by a second
instrument.** Stage 1 holds ~71% of self time at every shard count, essentially
all of it in one call — `torch.TensorBase.cpu`, the synchronisation point where
the transformer's output is materialised. The report's per-stage wall-clock
tables reach the same conclusion through completely different instrumentation,
which is meaningful corroboration.

**2. FAISS search is not a bottleneck, and its share *rises* with S.** Search
accounts for 2.9% → 3.9% as S goes 1 → 4. The direction is worth noting: each
shard's index is smaller, but the number of search calls per query grows with S,
and per-call overhead does not shrink proportionally. At this corpus size,
sharding adds search calls faster than it removes search work.

**3. Aggregation is free.** `parallel_merge_topk` is 0.7% inclusive and rounds
to 0.0% self. The two-level parallel merge is not where time goes at these shard
counts; the optimisation was worth making for asymptotic reasons, not measured
ones.

**4. BM25 is the second bottleneck, and a third of it is one-off.** Stage 4 is
~20%, split between per-query scoring (`_score_doc`, 14.5% over 2,000 calls) and
`build`, an 11.7% one-time index construction amortised over the run. In a
long-lived service `build` would vanish; in a 200-query benchmark it is
material, and reporting Stage 4 as "20% of query cost" without that split would
overstate the per-query cost.

**5. The evaluation gold search cannot be separated by function-level
profiling.** FAISS search call counts are exactly 200 × (S + 1): 400, 600, 1,000
at S = 1, 2, 4. The "+1" is the exact-index gold search used only to compute
recall. It calls the *same* `search_topk` function as production shard search,
so `cProfile` pools them: **50% / 33% / 20% of the profiled search calls are
evaluation-only**. The benchmark's own wall-clock instrumentation *does*
separate them (`eval_overhead_ms`), so the two instruments disagree by
construction. This is the same measurement-attribution problem the report
documents, arriving through a different tool.

## Bottleneck classification

| Category | Evidence | Verdict |
|---|---|---|
| **Serial bottleneck** | Stage 1 at ~71%, invariant in S; encoding is not sharded and runs once per batch on the coordinator | **Dominant.** The critical constraint. |
| Computation-bound | `_score_doc` 8.1% self, `findall` 5.3% self — dense inner loops over token bags | Secondary, in Stage 4. |
| Memory-bound | not established | No evidence gathered; `cProfile` cannot observe cache behaviour. |
| Communication-bound | not measurable here | These are standalone-mode profiles with no MPI ranks. |
| Synchronization-bound | not measurable here | `cProfile` sees Python frames only; FAISS's OpenMP barriers are invisible. |

We deliberately do **not** classify memory, communication or synchronisation
bottlenecks: the instrument used cannot see them, and asserting them from this
evidence would be unsupported.

## Ranked optimisation opportunities

**Priority 1 — Stage 1 encoding (~71%, serial).** All the time is in the
transformer forward pass and its device synchronisation. It is not sharded, so
adding shards cannot reduce it — which is precisely why the system's measured
throughput does not improve with S. Options: batch queries more aggressively;
use a smaller or quantised encoder; move encoding to a GPU; or cache embeddings
for repeated queries. *Validation:* re-profile and confirm Stage 1's share falls
while recall@10 is unchanged.

**Priority 2 — BM25 `build` (11.7%, one-off).** Index construction is charged to
every benchmark run. Persisting the built index would remove it from query-path
measurements entirely. *Validation:* Stage 4's share should drop by roughly the
`build` fraction with `_score_doc` unchanged.

**Priority 3 — BM25 `_score_doc` (8.1% self, 2,000 calls).** A pure-Python loop
over candidate tokens per query. Vectorising with a sparse matrix product, or
distributing the reranker across shard ranks (which would also remove the
coordinator memory bound noted in the report), are the two obvious routes.
*Validation:* self time per call falls with identical output rankings.

None of these has been implemented; this is a baseline, as the plan requires.

## Limitations

- **`cProfile` observes Python frames only.** Time inside FAISS's C++ code
  appears as a single built-in entry, and its internal OpenMP threads are
  invisible. The 2.9–3.9% attributed to Stage 2 is therefore a *lower bound* on
  true FAISS cost.
- **Profiling inflates runtime.** Profiled throughput is 621 QPS against a median of
  1,317 QPS unprofiled at S = 4 (three runs, `results/raw/profiling_baseline_s4.jsonl`),
  roughly 2.1× overhead. Shares are meaningful;
  absolute times are not comparable to the report's performance tables.
- **Deterministic, not sampling.** Per-call instrumentation overweights
  functions called very often — `findall` at 5,385 calls is measured with more
  overhead per unit work than `torch.cpu` at 4 calls.
- **Single-process only.** These are standalone-mode profiles. Per-rank
  profiling of the MPI path was not performed, so no MPI communication or
  synchronisation cost appears anywhere in this analysis.
- **`OMP_NUM_THREADS=1`.** Intra-rank thread scaling is outside what these
  profiles measure.
- **Single run per configuration**, consistent with the rest of the study; no
  dispersion is available.
