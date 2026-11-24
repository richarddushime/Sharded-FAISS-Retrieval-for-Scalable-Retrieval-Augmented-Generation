# Scaling RAG Retrieval with Sharded FAISS: Data Parallelism, Task Parallelism, and a BM25 Twist

*How combining MPI fan-out, a 4-stage thread pipeline, and lexical reranking turns a single-node vector search into a horizontally scalable retrieval layer — and what "task parallelism" really means.*

---

## The problem hiding inside your RAG system

Retrieval-Augmented Generation (RAG) is now the standard way to give language models access to fresh, domain-specific knowledge without fine-tuning. The idea is clean: before generating a response, retrieve the most relevant passages from a corpus, feed them as context to the model, and let it answer grounded in actual evidence.

What's less obvious is where the performance ceiling hides.

When your corpus grows beyond a few million vectors, the retrieval step — embedding the query, running approximate nearest-neighbor (ANN) search, and returning the top-k passages — starts to dominate end-to-end latency. A single-node FAISS index handles tens of thousands of queries per second on small corpora, but it's fundamentally limited by available RAM and a single CPU's throughput. If you need to search a billion vectors while hitting p99 latency under 50 ms, you need to distribute the index.

This project builds that distributed layer — not as a managed service, but as an open, inspectable, reproducible system using FAISS, MPI, Python threads, and BM25. More importantly, it uses this concrete engineering problem to demonstrate *all four required axes* of HPC parallelism, combined in a single pipeline.

---

## What "sharded retrieval" means

The core idea is horizontal partitioning. Instead of building one FAISS index over the entire corpus, we split the corpus into *S* shards by a stable hash over document IDs. Each shard owns a disjoint subset of the vectors and builds its own local FAISS index.

At query time:

1. The coordinator encodes the query text into a dense embedding vector.
2. It fans out the query to all *S* shard ranks via MPI broadcast.
3. Each shard searches its local index and returns its local top-*M* candidates.
4. The coordinator gathers all *S* × *M* candidates and merges them into a global top-*k*.

The critical parameter is *M* — the local candidate budget per shard. Setting *M* = *k* is dangerous: a true global neighbor that happens to rank 11th on one shard would be silently dropped. In practice you set *M* ≥ 2*k* or higher, accepting the communication and merge overhead in exchange for better recall.

---

## The four parallelism axes

Here is where the project goes beyond a standard distributed search tutorial. The HPC course requirement is explicit: you need **data parallelism AND task parallelism**, combined with **inter-node (MPI) AND intra-node (OpenMP-style threading)** parallelism. Not just one. Not one with a claim about the others. All four, combined.

### Axis 1 — Data parallelism (inter-node)

The *S* MPI shard ranks each run the **identical** FAISS ANN search routine over a **disjoint** corpus partition. Same algorithm, different data. This is the textbook definition of data parallelism.

```
Rank 1  →  search shard_0000/faiss.index  (docs 0, 4, 8, ...)
Rank 2  →  search shard_0001/faiss.index  (docs 1, 5, 9, ...)
Rank 3  →  search shard_0002/faiss.index  (docs 2, 6, 10, ...)
Rank 4  →  search shard_0003/faiss.index  (docs 3, 7, 11, ...)
```

All four ranks execute in parallel. This is the fan-out phase.

### Axis 2 — Data parallelism (offline build)

The offline index build also uses data parallelism. After embedding the full corpus, we use a `ThreadPoolExecutor` with one worker per shard to build all *S* FAISS indexes simultaneously. Each thread handles a different shard's `index.train()` and `add_with_ids()` calls independently.

```python
with ThreadPoolExecutor(max_workers=shard_count) as ex:
    futs = {ex.submit(_build_one_shard, shard, ...) for shard in range(S)}
    for fut in as_completed(futs):
        print("Built", fut.result())
```

### Axis 3 — Intra-node parallelism (OpenMP inside FAISS)

When a shard rank receives a batch of *nq* query vectors, instead of looping over them one at a time, it passes the entire matrix to FAISS at once:

```python
scores_matrix, ids_matrix = index.search(query_matrix, M)
# query_matrix shape: (nq, 384) — FAISS uses its internal OpenMP pool
# to search all nq queries in parallel within this one rank
```

FAISS's C++ backend uses OpenMP to parallelize the *nq* independent searches across CPU cores. This is thread-level (intra-node) data parallelism: same ANN operation on different query vectors, within one process. Controlled via `OMP_NUM_THREADS` or `faiss.omp_set_num_threads()`.

### Axis 4 — Task parallelism (the one that requires real thought)

This is where many distributed systems descriptions fall short. Claim: "we run encode, search, and merge in parallel" — but if they're running on different data partitions doing the same *kind* of computation, that's still data parallelism wearing a costume.

True task parallelism means **algorithmically different operations** executing simultaneously. The professor's exact words: *"Task parallelism is not covered. You need to parallelize totally different (algorithmically) tasks or steps."*

Our four stages are genuinely different algorithms:

| Stage | Algorithm | Data structures | Math |
|---|---|---|---|
| **1 — Encode** | Transformer: self-attention, layer norm, MLP | Dense float32 matrices | Matrix multiply, softmax |
| **2 — ANN Search** | IVF: cluster probe + distance scan; HNSW: graph traversal | Inverted file / navigable graph | Quantised inner product |
| **3 — Merge** | Min-heap merge over *S* sorted lists | Binary heap | Float32 comparison |
| **4 — Rerank** | BM25: TF × IDF lexical scoring | Sparse token bags, inverted IDF dict | Log, integer counts |

These four stages run in a **pipelined thread architecture** on the coordinator:

```
Thread-1  (Enc):   [enc B0]         [enc B1]         [enc B2]
Thread-2 (MPI):            [bcast0][gather0][bcast1][gather1]
Thread-3  (Merg):                           [merge+rerank B0] [merge+rerank B1]
Shard ranks (OMP):         [srch B0]        [srch B1]
```

At steady state, the coordinator's encoding of batch *B₁* overlaps with the shard search for batch *B₀*. The heap merge and BM25 reranking of *B₀*'s results overlap with the shard search for *B₁*. This is genuine task parallelism: three different algorithms running simultaneously on three different query batches.

---

## Why BM25 is the right Stage 4

We could have made Stage 4 another round of ANN search at a different granularity. But that would just be more data parallelism, not task parallelism. BM25 is the right choice because it is **computationally unrelated to ANN**:

- FAISS computes cosine similarity in a 384-dimensional continuous embedding space, approximated via inverted file quantization or HNSW graph traversal.
- BM25 computes a discrete relevance score over a bag of tokens using term frequency and inverse document frequency:

$$\text{score}(q, d) = \sum_{t \in q} \text{idf}(t) \cdot \frac{f(t,d) \cdot (k_1 + 1)}{f(t,d) + k_1 \cdot \left(1 - b + b \cdot \frac{|d|}{\text{avgdl}}\right)}$$

Different data structures (sparse token dictionaries vs. dense float arrays). Different mathematical operations (log and integer arithmetic vs. vectorized distance computation). Different memory access patterns (random token lookups vs. sequential vector scans).

Running BM25 reranking on batch *B₀*'s merged results while FAISS searches batch *B₁* is textbook task parallelism.

The implementation is clean:

```python
@dataclass
class BM25Index:
    @classmethod
    def build(cls, texts, ids):
        # tokenise corpus, build IDF table, compute average document length
        ...

    def rerank(self, query: str, candidate_ids: list[int], top_k: int) -> list[int]:
        q_tokens = _tokenize(query)
        scored = [(self._score_doc(q_tokens, idx), doc_id)
                  for doc_id in candidate_ids
                  if (idx := self._id_to_idx.get(doc_id)) is not None]
        scored.sort(reverse=True)
        return [did for _, did in scored[:top_k]]
```

---

## The pipeline in code

The coordinator's three-thread design is implemented with Python's `queue.Queue` as the connector between stages:

```python
enc_q  = queue.Queue(maxsize=3)   # encoded batches ready for MPI
res_q  = queue.Queue(maxsize=3)   # gathered results ready for merge

def encoder_thread():
    for batch_texts in batches:
        vecs = encoder.encode_texts(batch_texts)
        enc_q.put((batch_texts, vecs, encode_time))
    enc_q.put(None)  # sentinel

def merger_thread():
    while True:
        item = res_q.get()
        if item is None: return
        batch_texts, q_vecs, shard_candidates, t_gather = item

        for query_text, qv, cand_lists in zip(batch_texts, q_vecs, shard_candidates):
            # Stage 3: heap merge (parallel, T threads)
            merged = parallel_merge_topk(cand_lists, k, n_threads=merge_threads)
            # Stage 4: BM25 reranking — algorithmically distinct from Stage 2
            final_ids = reranker.rerank(query_text, merged.ids.tolist(), k)
            record_recall_and_timing(...)

# Main thread: MPI collectives (Stage 2 driver)
while True:
    item = enc_q.get()           # waits for encoder; encoder runs ahead
    if item is None: break
    batch_texts, q_vecs, t_enc = item

    comm.bcast(q_vecs, root=0)   # fan-out to shard ranks
    gathered = comm.gather(None, root=0)  # ← encoder thread overlaps here
    res_q.put((batch_texts, q_vecs, gathered[1:], gather_time))  # non-blocking push
```

The `queue.Queue(maxsize=3)` is essential: it bounds memory (pipeline doesn't run arbitrarily far ahead) while allowing each stage to absorb jitter without blocking the others. The `maxsize=3` means at steady state, the encoder can be up to 3 batches ahead of the MPI thread — enough to hide latency spikes in embedding.

---

## Parallel merge: O(S·M log k) → O((S/T)·M log k + T log k)

The sequential merge of *S* candidate lists, each of length *M*, costs O(*S* · *M* log *k*). With *S* = 16 shards and *M* = 100, that's 1,600 heap insertions per query, sequentially.

The two-level parallel merge splits the candidate lists into *T* chunks, each thread merges its chunk into a local top-*k* via min-heap, then a single sequential pass merges the *T* partial results:

```python
def parallel_merge_topk(cands, k, n_threads=4):
    chunk_size = (len(cands) + n_threads - 1) // n_threads
    chunks = [cands[i:i+chunk_size] for i in range(0, len(cands), chunk_size)]
    with ThreadPoolExecutor(max_workers=len(chunks)) as ex:
        partial_results = list(ex.map(lambda c: merge_topk(c, k), chunks))
    return merge_topk(partial_results, k)
```

For *T* = 4 threads: the parallel phase processes *S/T* = 4 candidate lists per thread (instead of 16 sequentially), then the final merge combines 4 partial results. At *S* = 16, *M* = 100, *k* = 10, this reduces heap-insertion work from ~3,200 to ~800 per-thread plus a tiny 40-operation final merge.

This is also intra-node task parallelism: the merge threads are doing heap sort (a different algorithm from ANN search) concurrently with the coordinator's MPI gather call for the next batch.

---

## Non-blocking straggler mitigation

The tail latency problem in distributed search is well-known. If one shard is slow — network jitter, CPU contention, GC pause — the coordinator blocks waiting, and p99 latency explodes. A wait-all policy minimises recall but maximises tail latency vulnerability.

We implement a timeout mode using MPI point-to-point communication. Each shard sends its batch id together with its candidate lists, always on the same tag, and the coordinator polls every shard with a matched probe until a hard deadline:

```python
def gather_with_timeout(comm, shard_ranks, batch_id, timeout_s, owed):
    results, waiting = {}, set(shard_ranks)
    deadline = time.perf_counter() + timeout_s
    while waiting and time.perf_counter() < deadline:
        for rank in list(waiting):
            msg = comm.improbe(source=rank, tag=REPLY_TAG)
            if msg is None:
                continue
            reply_batch, data = msg.recv()
            if reply_batch == batch_id:
                results[rank] = data
                waiting.discard(rank)
            else:
                owed[rank] -= 1      # a late reply from an earlier round: drop it

    for rank in waiting:
        results[rank] = None         # straggler: excluded from this round's merge
        owed[rank] += 1
    return results
```

Three details matter. MPI delivers one rank's messages on one tag in send order, so a late reply always arrives before that shard's next one and can be recognised by its batch id. Matched probes leave nothing pending to cancel and size each receive from the message (mpi4py's `irecv` uses a fixed 32 KiB buffer, which a 64-query batch already exceeds). And the replies still `owed` are received before the stop broadcast; otherwise a late shard would sit blocked in its send and never reach shutdown.

This lets you trade recall for tail latency: setting `--timeout-s 0.05` accepts a small recall drop (stragglers' candidates are lost) in exchange for capping each round's wait for the shards at 50 ms, however slow a shard becomes. End-to-end latency still adds encoding, merge and rerank on top of that wait. The relationship can be plotted as a recall@k vs p99 frontier — a key experiment for the final report.

---

## Measuring what actually happened: PipelineStats

Claims about task parallelism are only meaningful if you can measure the overlap. We instrument every stage and compute:

```
overlap_savings = max(0, sequential_sum_of_stages - actual_wall_time)
pipeline_speedup = sequential_sum / wall_time
```

A positive `overlap_savings` shows that stages overlapped. It does **not** show that the pipeline was faster than running the stages in sequence: stages that run side by side slow each other down, and that slow-down inflates `sequential_sum`. The honest measurement is to run the same stages twice — once one batch at a time (`--schedule sequential`), once pipelined — and divide the two wall times.

```python
@dataclass
class PipelineStats:
    totals: StageTimes   # accumulated per-stage seconds
    wall_s: float        # actual elapsed wall clock

    @property
    def overlap_savings_s(self):
        return max(0.0, self.totals.sequential_sum_s - self.wall_s)

    @property
    def pipeline_speedup(self):
        return self.totals.sequential_sum_s / self.wall_s
```

The benchmark output looks like:

```
[standalone-pipeline] pipeline report:
  queries=200  QPS=27.7  wall=7214.6ms  seq_sum=7431.2ms
  overlap_savings=216.6ms  speedup=1.03x
  stage_avg: encode=36.28ms search=0.17ms merge=0.03ms rerank=0.67ms
```

That report also timed the encoder's multi-second model load inside the window (hence `encode=36.28ms`; steady state is about 5.6 ms). Measured against a sequential run with the encoder warmed up, the pipeline gives **1.06×** — close to its ceiling of 1.12×, because encoding is 89% of each query's time and a pipeline can only hide the rest.

---

## Benchmark results (BEIR `scifact`, N=5,183)

These are real numbers from the artifact on the BEIR `scifact` corpus — real IR-benchmark passages with genuine queries and relevance judgments, not synthetic text — *k* = 10, *M* = 50 (superseding an earlier toy-corpus run of this same table; `scripts/ingest_beir.py` pulls this and any other BEIR corpus, e.g. `--dataset trec-covid` for the ~171k-doc run that actually clears the project's *N* ≥ 100k scaling target):

| Mode | Shards *S* | Recall@10 | p50 (ms) | p99 (ms) | QPS |
|---|---|---|---|---|---|
| Single-node Flat | 1 | 1.000 | 0.12 | 0.20 | 7,086 |
| Sharded standalone | 1 | 0.966 | 0.60 | 1.24 | 1,589 |
| Sharded standalone | 2 | 0.986 | 0.59 | 1.45 | 1,535 |
| Sharded standalone | 4 | 0.998 | 0.65 | 1.28 | 1,445 |
| MPI (mpirun, 5 ranks, local) | 4 | 0.998 | 8.63 | 375.81 | 27 |

A few observations:

**Recall@10 moves with shard count** (0.966 → 0.986 → 0.998) rather than sitting pinned at 1.000 — real passages have semantic structure for IVF quantization and BM25 reranking to act on. Resist reading that as an effect of sharding, though: the sweep varies two other things at the same time, and the last observation below returns to why the trend is not reportable.

**The MPI row is not comparable with the others.** The standalone rows time retrieval only (queries are encoded before the clock starts); the MPI row's 27 QPS includes encoding and, in that run, the model load. With the encoder warmed up, the MPI pipeline serves about 139 QPS end to end against 167 QPS standalone.

**Larger corpus, same direction.** On the full `trec-covid` corpus (*N* = 171,332), repeated runs with alternating order give 7,662 / 2,734 / 2,518 retrieval-only QPS at *S* = 1 / 2 / 4: sharding still makes this driver slower, because it searches the shards one after another on one core. An earlier single run had shown a 35% gain at *S* = 2; its *S* = 1 configuration ran first, cold, and the repeated runs do not reproduce it. Where sharding does pay is when the shards are searched *in parallel*: the strong-scaling study reaches 5.3× on ten cores with compressed vectors, and about 2.4× with uncompressed ones, which saturate the laptop's memory bandwidth.

**The scaling law is only partly identifiable from this data.** The model is

$$\text{QPS} \approx \frac{S}{\alpha \log S + \beta \cdot \text{RTT} + \gamma}$$

with α for coordination growing in shard count, β for the network round-trip penalty, and γ a
fixed per-query cost. Every run here shares one network condition, so β is collinear with the
intercept and the fit returns exactly 0 — a statement about the data, not a finding about
networks. Recovering β needs runs spanning several emulated RTT conditions, which the code
supports (`run_bench.py --rtt-ms`, `wan_emulation.sh`) but which have not been performed. The
index-family sweep is likewise built and not run.

**What is not measured here.** Single machine, single runs, no warm-up, three shard counts,
one client driver. And the recall column above moves with *S* for a reason that is *not*
sharding: the sweep holds `nprobe` fixed while the effective `nlist` shrinks with shard size,
so each shard examines a larger fraction of its own index as *S* grows, and the candidate pool
grows linearly in *S* as well. Both push recall the same way partitioning would. That trend is
therefore reported nowhere as a finding — separating it needs a controlled sweep holding the
examined fraction and the total candidate budget constant.

---

## The globally-consistent ID problem

One subtle correctness issue deserves attention. When you shard a corpus across *S* indexes and then merge results, the IDs returned by each shard's `index.search()` must mean the same thing on all shards. By default, FAISS returns *internal* sequential offsets (0, 1, 2, ... within each shard's own index) — completely meaningless for cross-shard comparison.

The fix is `IndexIDMap2`: a thin wrapper that stores and returns your *actual* document IDs:

```python
inner_index = faiss.IndexIVFFlat(quantizer, d, nlist, metric)
id_index = faiss.IndexIDMap2(inner_index)
id_index.add_with_ids(vectors, doc_ids)  # stores your IDs, not internal offsets
```

Now `id_index.search(q, k)` returns your globally unique document IDs, which the coordinator can compare across shards and evaluate against the gold reference without any ID remapping. This is a one-line change, but getting it wrong silently produces incorrect recall measurements.

---

## Running it yourself

The artifact requires Python ≥ 3.10, FAISS, mpi4py, and sentence-transformers. Everything runs in Docker if you don't want to install MPI locally:

```bash
git clone <repo>
docker compose build
docker compose run --rm mpi-sim   # defaults to BEIR trec-covid, ~171k docs
# smaller/faster: docker compose run --rm -e BEIR_DATASET=scifact mpi-sim
```

For local Python development:

```bash
pip install -e .
python scripts/ingest_beir.py --dataset scifact --out data/scifact.jsonl
python scripts/build_index.py \
  --input-jsonl data/scifact.jsonl --out indexes/scifact/s4 \
  --shards 4 --index-kind ivf_flat --omp-threads 4
python scripts/run_bench_mpi.py \
  --index-root indexes/scifact/s4 --shards 4 \
  --mpi-batch 16 --merge-threads 4 --use-rerank
```

(Want the real *N* ≥ 100k scaling run instead of the quick `scifact` walkthrough above? `python scripts/ingest_beir.py --dataset trec-covid --out data/trec_covid.jsonl` — bigger download, non-trivial CPU embedding time for ~171k docs, but it's the corpus that actually clears the target.)

The `--mpi-batch 16` argument is key: it controls how many queries are bundled per MPI round-trip. Setting it to 1 gives you essentially sequential behavior (encode one query → bcast → gather → merge → repeat). Setting it to 64 lets the pipeline run deep, maximizing the overlap between encoding and searching.

---

## What's left

The artifact covers the architecture, all four parallelism axes, and correctness validation. The remaining experimental work to convert this into a full IPDPS-style paper:

1. **Scale up**: use a corpus of ≥ 100k documents with IVF-Flat, HNSW, and IVF-PQ indexes. This is where ANN approximate indexes start degrading recall under sharding, and where the communication/search ratio becomes favorable for distributed retrieval.

2. **Run on more than one machine**: on one laptop all ranks share one memory bus and one GPU, which caps both the retrieval speedup and the end-to-end speedup (see `docs/single_machine_limits.md`).

3. **Recall vs p99 frontier**: sweep `--timeout-s` from 0 (wait-all) to 0.5 (aggressive straggler cutoff). Plot recall@10 on the Y axis, p99 latency on the X axis. This is the operational knob that lets a production deployment trade quality for tail latency.

4. **WAN emulation**: add artificial RTT with Linux `tc netem` and fit the β parameter in the scaling law. This quantifies how much of the QPS ceiling is due to communication overhead vs. compute.

5. **Replicate the encoder**: with encoding at 89% of query time, only parallel encoders (several GPUs or nodes) can make the end-to-end speedup significant.

---

## Key takeaways

**Sharding is not free.** The communication and merge overhead is real, and at small corpus sizes it dominates. The win from sharding comes when per-shard ANN search cost exceeds the communication round-trip — which requires both a large corpus and approximate (not exact) indexes.

**Data parallelism and task parallelism are genuinely different.** Data parallelism = same algorithm, different data. Task parallelism = different algorithms, different data. If your "task parallelism" is just running the same ANN search on different shards, it's data parallelism. The four-stage pipeline (transformer → IVF/HNSW → heap sort → BM25) is what makes this claim real.

**BM25 is not just an add-on.** In a production RAG system, dense retrieval finds semantically similar passages but misses exact keyword matches. BM25 reranking recovers them. Running BM25 in Stage 4 concurrently with the next round's dense search gives you both quality improvement and task-parallel efficiency. It is the one architectural decision that simultaneously advances retrieval quality and satisfies a parallelism requirement.

**Measure the speedup, not the overlap.** A pipeline without instrumentation is just a claim, but overlap is not speedup either. Run the same stages sequentially and pipelined and compare wall times; compare the result with Σ stage / max stage, the most a pipeline can give. If one stage dominates, no pipeline will help — speed up or replicate that stage instead.

---

*The full implementation is available in the repository. The paper (`paper/main.tex`) includes formal system model, MPI protocol description, parallelism taxonomy table, and TikZ pipeline diagrams.*

---

**Tags:** `#HPC` `#MachineLearning` `#RAG` `#FAISS` `#MPI` `#Python` `#DistributedSystems` `#VectorSearch`
