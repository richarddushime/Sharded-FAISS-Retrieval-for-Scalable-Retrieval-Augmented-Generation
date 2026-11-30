# Profiling Summary

All figures from `profiling/results/hotspots.json` and the `pstats` files beside
it. Percentages are of **profiled CPU self time**, not of wall-clock latency;
see *Limitations*.

## Configuration

Apple M4, macOS. BEIR `scifact` (N = 5,183), 200 queries, k = 10, M = 50, IVF-Flat, `nprobe` 16,
merge threads 4, BM25 on, `OMP_NUM_THREADS=1`, standalone pipeline, S ∈ {1,2,4}.
Deterministic `cProfile`; startup, import and model-hub I/O excluded.

## Per-stage share of self time

| Pipeline stage | S=1 | S=2 | S=4 |
|---|---:|---:|---:|
| Stage 1 — encode (transformer) | 71.8% | 71.6% | 71.4% |
| Stage 2 — FAISS search | 2.7% | 2.6% | 3.2% |
| Stage 3 — top-k merge | 0.2% | 0.3% | 0.6% |
| Stage 4 — BM25 rerank | 19.1% | 20.6% | 20.3% |
| Evaluation only (`recall_at_k`) | 0.0% | 0.0% | 0.0% |
| I/O and setup | 1.6% | 1.6% | 1.6% |
| other (matches no rule) | 4.5% | 3.2% | 2.9% |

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

**1. Encoding dominates, confirmed by a second instrument.** Stage 1 holds ~71%
of self time at every shard count, almost all of it in one call,
`torch.TensorBase.cpu`: the point where the transformer's output is copied back
from the GPU, so the CPU thread waits there while the GPU computes. The report's
per-stage wall-clock timers reach the same conclusion (89% of query time).

**2. FAISS search is small, and does not shrink as shards get smaller.** Search
accounts for 2.7%, 2.6% and 3.2% at S = 1, 2, 4. Each shard's index is smaller,
but the number of search calls per query grows with S, and per-call overhead
does not shrink with the shard; at this corpus size sharding adds search calls
about as fast as it removes search work.

**3. Aggregation is cheap, and grows with S.** The merge stage is 0.2%, 0.3% and
0.6% of self time at S = 1, 2, 4, as each query merges more candidate lists;
`parallel_merge_topk` itself is 0.7% inclusive with almost no self time. At
these shard counts merging is too small a share for the two-level design to matter.

**4. BM25 is the second bottleneck, and a third of it is one-off.** Stage 4 is
~20%, split between per-query scoring (`_score_doc`, 14.5% over 2,000 calls) and
`build`, an 11.7% one-time index construction amortised over the run. A
long-running service builds the index once, so the ~20% overstates the
per-query cost of reranking.

**5. The evaluation gold search cannot be separated by function-level
profiling.** FAISS search call counts are exactly 200 × (S + 1): 400, 600, 1,000
at S = 1, 2, 4. The "+1" is the exact-index gold search used only to compute
recall. It calls the *same* `search_topk` function as production shard search,
so `cProfile` pools them: **50% / 33% / 20% of the profiled search calls are
evaluation-only**. The benchmark's own wall-clock instrumentation *does*
separate them (`eval_overhead_ms`), so the two instruments report different
search costs.

## Bottleneck classification

| Category | Evidence | Verdict |
|---|---|---|
| **Serial bottleneck** | Stage 1 at ~71%, invariant in S; encoding is not sharded and runs once per batch on the coordinator | **Dominant** |
| Computation-bound | `_score_doc` 8.1% self, `findall` 5.3% self — dense inner loops over token bags | Secondary, in Stage 4. |
| Memory-bound | not established | No evidence gathered; `cProfile` cannot observe cache behaviour. |
| Communication-bound | not measurable here | These are standalone-mode profiles with no MPI ranks. |
| Synchronization-bound | not measurable here | `cProfile` sees Python frames only; FAISS's OpenMP barriers are invisible. |

Memory, communication and synchronisation bottlenecks are not classified,
because `cProfile` cannot observe them.

## Ranked optimisation opportunities

**Priority 1 — Stage 1 encoding (~71%, serial).** The time is the transformer's
forward pass on the GPU and the copy of its output back to the CPU. It is not
sharded, so adding shards cannot reduce it, which is why measured throughput
does not improve with S. Measured since this baseline: larger query batches did
not lower the GPU's time per query (batch sizes 16–128,
[single_machine_limits.md](../docs/single_machine_limits.md) L3), while
replicating the encoder on two CPU ranks raised end-to-end throughput 1.39×
(`results/raw/pipeline_encoders.jsonl`). Remaining options: a smaller or
quantised encoder, or caching embeddings of repeated queries. *Validation:*
re-profile and confirm Stage 1's share falls while recall@10 is unchanged.

**Priority 2 — BM25 `build` (11.7%, one-off).** Index construction is charged to
every benchmark run. Persisting the built index would remove it from query-path
measurements entirely. *Validation:* Stage 4's share should drop by roughly the
`build` fraction with `_score_doc` unchanged.

**Priority 3 — BM25 `_score_doc` (8.1% self, 2,000 calls).** A pure-Python loop
over candidate tokens per query. Vectorising with a sparse matrix product, or
distributing the reranker across shard ranks (which would also remove the
coordinator memory bound noted in the report), are two possible routes.
*Validation:* self time per call falls with identical output rankings.

Apart from the encoder replicas, none of these is implemented; these profiles
are the baseline they would be measured against.

## Limitations

- **`cProfile` observes Python frames only.** Time inside FAISS's C++ code is
  charged in full to the built-in call that enters it
  (`faiss._swigfaiss.IndexIDMap_search`, 400 / 600 / 1,000 calls), so it is
  counted but cannot be broken down, and FAISS's internal OpenMP threads are not
  seen. Because evaluation searches are pooled in (Finding 5), Stage 2's share
  is an **upper** bound on production search cost.
- **Profiling inflates runtime.** Profiled throughput is 621 QPS against a median of
  1,317 QPS unprofiled at S = 4 (three runs, `results/raw/profiling_baseline_s4.jsonl`),
  roughly 2.1× overhead. Shares are meaningful;
  absolute times are not comparable to the report's performance tables.
- **Deterministic, not sampling.** Per-call instrumentation overweights
  functions called very often — `findall` at 5,385 calls is measured with more
  overhead per unit work than `torch.cpu` at 4 calls.
- **Stage attribution is rule-based.** `summarize_profile.py` assigns frames by
  file and function name; built-ins inherit the stage of their main caller, and
  frames matching no rule stay in "other" (2.9–4.5%) rather than being forced
  into a stage.
- **Single-process only.** These are standalone-mode profiles. Per-rank
  profiling of the MPI path was not performed, so no MPI communication or
  synchronisation cost appears anywhere in this analysis.
- **`OMP_NUM_THREADS=1`.** Intra-rank thread scaling is outside what these
  profiles measure.
- **Single run per configuration.** The performance measurements elsewhere in the
  project are medians of 3–5 runs; here no dispersion is available.
