# Implementation Notes

Current state of the artifact aligned with `paper/main.tex` and HPC course requirements.

---

## HPC requirements checklist

| Requirement | Status | How |
|---|---|---|
| Data parallelism | **Done** | S MPI shard ranks each run identical FAISS ANN on disjoint corpus partitions |
| Task parallelism | **Done** | 4-stage pipeline: Encoder ∥ FAISS ANN ∥ Heap merge ∥ BM25 reranking — all algorithmically distinct |
| Inter-node (MPI-like) | **Done** | `mpi4py` bcast/gather; straggler timeout via `irecv`/`isend` |
| Intra-node (OpenMP) | **Done** | FAISS `batch_search_topk` passes `(nq,d)` matrix → FAISS internal OpenMP; `parallel_merge_topk` via `ThreadPoolExecutor` |
| Combine data + task | **Done** | Data ∥ on shard ranks simultaneously with task ∥ pipeline on coordinator |
| Combine inter + intra | **Done** | MPI across ranks; OpenMP threads within each shard rank |

---

## 4-stage task-parallel pipeline

The four stages are **algorithmically distinct** — this is the criterion the professor requires for genuine task parallelism (not "same search on different data").

| Stage | Algorithm | Data structures | Implementation |
|---|---|---|---|
| 1 — Encode | Transformer forward pass (attention + MLP) | Dense float32 matrices | `Encoder.encode_texts()` → sentence-transformers |
| 2 — ANN search | IVF cluster probing / HNSW graph traversal | Inverted file or graph index | `batch_search_topk()` → FAISS C++ + OpenMP |
| 3 — Merge | Min-heap over sorted score lists | Binary heap, float32 comparisons | `parallel_merge_topk()` → `ThreadPoolExecutor` |
| 4 — Rerank | BM25 TF×IDF: `Σ idf(t)·(tf·(k1+1))/(tf+k1·(1-b+b·dl/avgdl))` | Sparse token bags, inverted IDF dict | `BM25Index.rerank()` |

Stages 3 and 4 run in the same Thread-2 on the coordinator. At steady state:
- Stage 1 (enc B_{i+1}) overlaps with Stage 2 (search B_i)
- Stages 3+4 (merge+rerank B_{i-1}) overlap with Stage 2 (search B_i)

---

## Module inventory

### `src/sharded_faiss/rerank/bm25.py` — BM25Index

The reranker is built offline once from corpus text stored in `meta.jsonl` alongside each shard. It is loaded only on the coordinator (rank 0).

```python
# Build (once, offline)
reranker = BM25Index.build(texts, ids)          # tokenises, computes IDF table

# Query time (Stage 4, Thread-2)
final_ids = reranker.rerank(query_text, merged_ids, top_k)
```

**Why BM25 satisfies "algorithmically distinct":**
- ANN: dense cosine/inner-product distance in ℝ^384, computed via quantised approximate search
- BM25: sparse term-frequency × inverse-document-frequency over tokenised word bags — integer counters, log arithmetic, no vectors

### `src/sharded_faiss/merge/topk.py` — parallel_merge_topk

```python
def parallel_merge_topk(cands, k, n_threads=4):
    # Phase 1: T threads, each merges a chunk of shard candidates → local top-k
    # Phase 2: single sequential merge of T partial results
    # Complexity: O((S/T)·M log k) ∥ + O(T log k) sequential
```

Falls back to sequential `merge_topk` when `n_threads <= 1` or `len(cands) <= n_threads`.

### `src/sharded_faiss/index/search.py` — batch_search_topk

```python
def batch_search_topk(index, query_matrix, top_k):
    # query_matrix shape: (nq, d)
    # FAISS calls index.search(q_matrix, k) which uses internal OMP threads
    # Returns BatchSearchResult with ids (nq, k), scores (nq, k)
```

Shard ranks call this instead of looping over individual queries, giving FAISS the full batch to parallelise with OpenMP.

### `src/sharded_faiss/observability/metrics.py` — PipelineStats

```python
ps = PipelineStats()
for each query:
    ps.add(StageTimes(encode_s=..., search_s=..., merge_s=..., rerank_s=...))
ps.wall_s = total_wall_time

# Reports:
#   sequential_sum_s = sum of all stage times
#   overlap_savings_s = max(0, sequential_sum - wall)   ← positive = task parallelism helped
#   pipeline_speedup = sequential_sum / wall
ps.print_report()
```

### `src/sharded_faiss/config.py` — PipelineConfig

```python
@dataclass(frozen=True)
class PipelineConfig:
    mpi_batch_size: int = 16      # queries per MPI bcast/gather round
    merge_threads: int = 4        # workers for parallel_merge_topk
    use_rerank: bool = True       # enable BM25 Stage 4
    timeout_s: float = 0.0        # 0 = wait-all; >0 = straggler cutoff
    encode_queue_depth: int = 3   # pipeline buffer depth
    result_queue_depth: int = 3
```

---

## MPI protocol (batch mode)

Each round:
1. Coordinator → all ranks: `comm.bcast(nq, root=0)` — query count (0 = stop)
2. If nq > 0: `comm.bcast(q_vecs, root=0)` — float32 matrix (nq, d)
3. Shard ranks: `batch_search_topk(index, q_vecs, M)` — uses FAISS OpenMP internally
4. All ranks: `comm.gather(batch_results, root=0)`
5. Coordinator: pushes gathered results to merge queue (Thread-2)

If `--timeout-s > 0`:
- Shards use `comm.isend(results, dest=0, tag=batch_id % 997)` (non-blocking)
- Coordinator uses `comm.irecv(source=rank, tag=...)` with `.test()` polling loop
- Stragglers cancelled after deadline → excluded from merge (recall↓, p99↓)

---

## Offline parallel index build

```
build_index.py:
  1. Embed full corpus (sequential, GPU/CPU batched)
  2. hash_partition(ids, S) → assign each doc to a shard
  3. ThreadPoolExecutor(max_workers=S):
       for each shard in parallel:
         ShardStore.write(vectors, ids, meta)
         build_index(cfg, vectors, ids)    # FAISS train + add, uses OMP
         save_index(index, path)
```

This is data parallelism at build time: same index-build algorithm on disjoint shard partitions.

---

## Milestones

| Milestone | Status |
|---|---|
| M0: Single-node correctness + recall | **Done** — `run_bench_single.py` |
| M1: MPI shard fan-out / gather + global merge | **Done** — `run_bench_mpi.py` MPI path |
| M2: Task parallelism — 4-stage pipeline | **Done** — Thread-1/2/3 + BM25 Stage 4 |
| M2a: Parallel merge (intra-coordinator OMP) | **Done** — `parallel_merge_topk` |
| M2b: Batch FAISS search (intra-shard OMP) | **Done** — `batch_search_topk` |
| M3: Straggler timeout / tail latency | **Done** — `irecv` polling on coordinator; point-to-point `isend` on shards (protocol-mismatch bug fixed, see below) |
| M3a: Per-stage timing + overlap accounting | **Done** — `PipelineStats.overlap_savings_s`, now excludes recall-eval overhead (see below) |
| M4: Index family sweep (IVF/HNSW/PQ) | **Pending** — `faiss_factory.py` supports all; sweeps TBD |
| M4a: Parameter sweeps (nlist, nprobe, M, T) | **Partial** — `nlist` now auto-scales to shard size (`_effective_nlist`, ~39 pts/centroid) instead of collapsing to 1 pt/cluster on small shards; nprobe/M/T sweeps still TBD |
| M4b: Scaling law fit with confidence intervals | **Partial** — `fit_scaling_law` in `run_bench.py` now also fits an RTT term (β) when results span >1 RTT condition via `--rtt-ms`; CI TBD |
| M5: WAN emulation + recall vs RTT curves | **Pending** — `wan_emulation.sh` ready, `run_bench.py --rtt-ms` ready to record the condition; multi-node/emulated run TBD |
| M5a: Full pipeline speedup table in paper | **Pending** — Table 3 in `main.tex` awaits real numbers |

---

## Fixes applied (2026-07-15 code review)

1. **MPI collective/point-to-point protocol mismatch in the straggler-timeout path** (`run_bench_mpi.py`). When `--timeout-s > 0`, shard ranks used to call `comm.isend(...)` *and then* `comm.gather(None, root=0)` every round, while the coordinator only ever drained that round with point-to-point `irecv`/`.test()`/`.cancel()` (`_gather_with_timeout`) — it never called a matching `comm.gather()` except once, at shutdown. Mixing an unmatched collective call in with a point-to-point protocol is undefined behavior per the MPI standard (call counts on a communicator must match across ranks). Removed the extraneous `comm.gather(None, ...)` from the shard side; the isend/irecv pair is sufficient.
   - Verified with real `mpirun -np 5` (Open MPI 5.0.9): the fixed code completes cleanly under `--timeout-s`. The pre-fix version was also exercised directly under `mpirun` for this write-up — on this single-node, shared-memory setup it did *not* visibly hang (Open MPI's eager protocol buffers the tiny pickled `None` payload without requiring the receiver to be synchronized), but the shard-side `gather()` calls were still unmatched by any receive on the coordinator every round — i.e. real, silently leaked, un-drained messages on every batch, exactly the failure mode already flagged in limitation #2 below for WAN deployments (larger RTT / different transport / a different MPI implementation could turn this into a hang or an allocation failure instead of a silent leak). Fixed regardless of whether a given environment happens to hide it.

2. **Degenerate IVF quantizers on small shards** (`faiss_factory.py`). `nlist` used to be clamped down to `n` whenever a shard had fewer vectors than the configured `nlist` (default 4096) — i.e. one point per centroid, a close-to-useless quantizer. Added `_effective_nlist()`, which keeps `nlist` within FAISS's own guidance (~39+ training points/centroid, `nlist ~ 4·sqrt(n)`) instead of blindly matching `n`. Verified on the toy corpus: shards of 3000/1500/750/375 vectors now train with ~39-42 points/cluster instead of 1.

3. **Recall-eval overhead leaking into pipeline timing** (`run_bench_mpi.py`, `run_bench.py`). The exact gold-index search used only to compute `recall@k` was untimed and ran on the same thread that owns the pipeline's critical-path wall clock, so it silently inflated `wall_s` without being counted in `sequential_sum_s` — understating `overlap_savings`/`pipeline_speedup`, and in `run_bench.py` (the shard-count sweep that `fit_scaling_law` consumes) it inflated every per-query latency and deflated every QPS point by a roughly constant amount that doesn't shrink with shard count, which can distort the fitted scaling curve. Gold search is now timed separately (`eval_overhead_s`/`eval_overhead_ms_avg`) and excluded from `wall_s`/QPS/per-query latency; it's still reported for transparency.

4. **Scaling-law fit had no path to recover β**. `fit_scaling_law` only ever fit the 2-parameter local model (`S/QPS ≈ α·logS + γ`); the proposal's WAN term (`β·RTT`) had no way to enter the fit even once WAN data existed. `run_bench.py` now accepts `--rtt-ms` (recorded per run in `BenchResult.rtt_ms`), and `fit_scaling_law` fits the 3-parameter model `S/QPS ≈ α·logS + β·RTT + γ` whenever the input spans more than one RTT condition, falling back to the 2-parameter fit otherwise.

5. **Toy corpus retired; default corpus is now real BEIR benchmark data.** Added `scripts/ingest_beir.py`, which pulls a BEIR dataset from the public mirror and converts it into this project's `{id, text}` schema, plus a matching `*_queries.jsonl` / `*_qrels_<split>.tsv` (remapped to project ids) for future recall-against-ground-truth evaluation — something the synthetic toy corpus could never provide (BM25/random word-salad text has no real relevance structure to check recall against). `data/toy.jsonl`, `indexes/toy/`, and `results/toy_bench*` were deleted; `indexes/scifact/{s1,s2,s4}` and `results/scifact_bench.jsonl` (BEIR `scifact`, N=5,183) took their place, verified via a real `scripts/build_index.py` + `scripts/run_bench.py` run. Concretely better signal than the toy corpus: recall@10 now actually varies with shard count (0.966 at S=1 → 0.986 at S=2 → 0.998 at S=4) instead of sitting pinned at 1.0000 everywhere — the toy corpus was too easy (near-duplicate short synthetic phrases) to show the recall/sharding trade-off the proposal is about. `make_toy_dataset.py` is kept in the repo as a manual, zero-network last resort (not deleted), but is no longer wired into any entrypoint's default corpus logic.

6. **Docker/K8s corpus upgraded from `scifact` to `trec-covid`, with `scifact` now the fallback (not `make_toy_dataset.py`).** `docker_mpi_sim.sh` and `k8s/job-mpi-sim.yaml` now default `BEIR_DATASET=trec-covid` (~171k docs — clears the `N≥100k` target directly, no `--max-docs` needed), with `BEIR_DATASET=scifact` as an explicit, much cheaper backup (~5k docs, downloads/embeds in under a minute) for CI or low-bandwidth environments — replacing the earlier `CORPUS_SOURCE=beir|toy` toggle, which is gone now that both tiers are real BEIR data. `k8s/job-mpi-sim-emptydir.yaml` (no PVC — nothing persists between runs) deliberately keeps `scifact` as *its* default instead, since paying the ~171k-doc download/embed cost on every single ephemeral run would defeat the point of a quick smoke test; the PVC-backed `job-mpi-sim.yaml` amortizes that cost across retries, which is what makes `trec-covid` practical as *its* default. Both accept `BEIR_MAX_DOCS` to cap either dataset without switching.

7. **Task-parallelism overlap/speedup measured at a second, larger corpus scale (`trec-covid`, capped to 50,000 docs via `--max-docs`, 12,500/shard at S=4 — not the full ~171k).** Motivated by a question about whether the pipeline's task parallelism is genuinely real (answer: yes — `overlap_savings` is measured, not asserted, and can only be positive if the encode/merge/rerank threads actually ran concurrently) and whether it could be made more convincing at larger scale. It measurably improved: standalone `overlap_savings` 216.6ms→556.5ms and speedup 1.03×→1.08×; MPI `overlap_savings` 347.0ms→818.6ms and speedup 1.05×→1.13× (both vs. the `scifact` numbers in item 5, 200 queries each). Notably, the mechanism was *not* what was predicted going in — FAISS's IVF search stayed nearly flat (0.17ms→0.23ms standalone) even at 12,500 vectors/shard, meaning search never became large enough to rival encode's ~36ms the way a naive "bigger corpus → bigger search time" argument would suggest; the improvement is real and reproducible but its exact mechanism (plausibly BM25's larger in-memory corpus, or scheduling variance) isn't fully isolated from a single run each. Recall@10 at this scale: 0.964 (down slightly from `scifact`'s upper range, consistent with a harder, more realistic corpus). The full ~171k-doc run (no `--max-docs` cap) remains future work.

---

## Known limitations

1. **BM25 index lives entirely on coordinator**: requires all corpus text to fit in coordinator memory. For large corpora, distribute text to shards and have shard ranks score their local candidates before gather.

2. **Straggler timeout — isend still unmatched under real packet loss/WAN**: the coordinator-side protocol mismatch (comm.gather() vs point-to-point) is fixed (see above), but the deeper issue remains: on a straggler cutoff, the shard's `isend` is never matched by a receive (the coordinator cancelled its `irecv`), so the message is simply abandoned to whatever buffering the MPI implementation provides. That's fine for shared-memory/single-node (as measured above), but for real WAN multi-node deployments a proper ACK handshake is still needed so shards learn their result was dropped rather than leaving it to implementation-defined buffer behavior.

3. **The corpus actually built/measured so far (BEIR `scifact`, N=5,183) is still below the N≥100k scaling target.** It's real IR-benchmark data (an improvement over the retired toy corpus — see Fixes #5), but still too small to see meaningful IVF/HNSW recall degradation under heavy sharding or realistic communication/merge ratios. Docker/K8s already default to `trec-covid` (~171k docs — see Fixes #6) precisely to close this gap; running that same dataset through `scripts/build_index.py` / `scripts/run_bench.py` locally (or `--dataset fiqa`/`quora` scaled with `--max-docs`) is what's still pending to update Tables 1–2 in `paper/main.tex` and get a real scaling-law fit.

4. **Embedding dominates at small scale**: `T_encode >> T_search` on a corpus this size makes pipeline overlap savings hard to observe. Use `--mpi-batch 64` and a larger BEIR corpus (see #3).

5. **BM25 vocabulary loaded from coordinator meta.jsonl only**: currently loads shard_0000's text only for query sampling. Full BM25 build loads all shard meta.jsonl files sequentially — should be parallelised for large corpora.

6. **No unit tests for core algorithms**: `scripts/check_shard_correctness.py` is integration-style and needs a built index on disk. `merge_topk`/`parallel_merge_topk` (ties, empty candidate lists, `k` > available candidates) and `BM25Index` (empty query, all-OOV tokens) have no isolated unit tests.

---

## Remaining experiments to run

```bash
# Get a corpus that actually clears the N>=100k target (see limitation #3)
python scripts/ingest_beir.py --dataset trec-covid --out data/corpus.jsonl

# Shard scaling (S = 1, 2, 4, 8)
for S in 1 2 4 8; do
  python scripts/build_index.py --input-jsonl data/corpus.jsonl \
    --out indexes/corpus/s$S --shards $S --index-kind ivf_flat
done
python scripts/run_bench.py --index-base indexes --dataset corpus --shards-list 1,2,4,8 \
  --merge-threads 4 --use-rerank --out results/scaling.jsonl

# Pipeline speedup: pipelined vs sequential (--no-rerank --mpi-batch 1 = sequential-like)
mpirun -np 5 python scripts/run_bench_mpi.py --index-root indexes/corpus/s4 \
  --shards 4 --mpi-batch 1 --no-rerank  # sequential baseline
mpirun -np 5 python scripts/run_bench_mpi.py --index-root indexes/corpus/s4 \
  --shards 4 --mpi-batch 64 --use-rerank  # pipeline mode

# Straggler sweep
for TO in 0 0.01 0.05 0.1; do
  mpirun -np 5 python scripts/run_bench_mpi.py --index-root indexes/corpus/s4 \
    --shards 4 --timeout-s $TO
done

# WAN emulation (Linux only, requires root)
sudo bash scripts/wan_emulation.sh add 50ms
mpirun -np 5 python scripts/run_bench_mpi.py --index-root indexes/corpus/s4 --shards 4
sudo bash scripts/wan_emulation.sh del
```
