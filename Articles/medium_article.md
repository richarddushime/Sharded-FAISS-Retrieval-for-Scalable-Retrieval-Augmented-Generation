# Scaling RAG Retrieval with Sharded FAISS: Data Parallelism, Task Parallelism, and What One Laptop Can Prove

*A horizontally sharded vector-search layer built from FAISS, MPI, Python threads and BM25, taken apart stage by stage, with measurements that show where parallelism pays and where it does not.*

---

## The retrieval step of a RAG system

Retrieval-Augmented Generation (RAG) gives a language model access to a document collection without fine-tuning: before answering, the system embeds the question, finds the most similar passages in a vector store, and passes them to the model as context.

![The RAG pipeline: sources are embedded into a vector store; a prompt is embedded, the retriever finds matching text, and prompt plus retrieved text go to the LLM.](images/RAG.png)

This article is about step 6, the retriever. FAISS (Facebook AI Similarity Search) answers the question "which *k* of the *N* stored vectors are most similar to this query vector?". On one machine, a single FAISS index is limited by that machine's memory and memory bandwidth. Splitting the index across processes, or across machines, is the standard way past that limit, and it raises three questions this project answers with code and measurements:

1. How do you split the index so the answer stays correct?
2. Which parts of the query path can run in parallel, and how?
3. How much faster does it actually get, and what stops it?

The project was built for a High Performance Computing course whose requirement was explicit: combine **data parallelism** with **task parallelism**, and **inter-process (MPI)** with **intra-process (OpenMP)** parallelism, in one system. The code is open source; every number below comes from its committed results or from scripts in the repository, measured on one Apple M4 laptop (4 performance + 6 efficiency cores, 16 GB).

---

## The system at a glance

The corpus is split into *S* shards. Each shard gets its own FAISS index, built offline. At query time a coordinator process (MPI rank 0) runs four stages, and ranks 1 … *S* each search one shard:

| Stage | Work | Runs on |
|---|---|---|
| 1. Encode | Transformer turns query text into a 384-dimensional vector | Coordinator thread, Apple GPU |
| 2. Search | Each shard finds its local top-*M* candidates | One MPI rank per shard, OpenMP threads inside |
| 3. Merge | Combine the *S* local lists into a global top-*k* | Coordinator thread |
| 4. Rerank | Reorder the top-*k* with BM25 keyword scoring | Coordinator thread (same as merge) |

Parallelism appears at three nested levels:

| Level | Kind | What runs in parallel |
|---|---|---|
| 1 | **Task parallelism** | The four algorithmically different stages, overlapped across successive query micro-batches |
| 2 | **Data parallelism, inter-process** | The same search on disjoint corpus partitions, one MPI rank each |
| 3 | **Data parallelism, intra-process** | The queries of one micro-batch, split over OpenMP threads inside FAISS |

Two more forms sit outside the query path: the encoder runs on the GPU (device parallelism), and the offline build constructs all shard indexes at once with a `ThreadPoolExecutor`. The sections below follow a query through the system using one real example from the BEIR *scifact* benchmark (5,183 scientific abstracts, 300 test queries): query #159, *"Macrolides have no protective effect against myocardial infarction."*

---

## Offline: building the shards

### Partitioning by id

Each document goes to shard `id mod S`. This is a pure function of the id, so every build and every machine agrees on where a document lives, and contiguous ids give shards that differ in size by at most one. With *S* = 4, scifact's 5,183 documents split 1,296 / 1,296 / 1,296 / 1,295.

![Document ids 0–71 coloured by shard (id mod 4), and the resulting shard sizes.](images/stage2_search_1_partition.png)

### Four index families

`build_index()` in `src/sharded_faiss/index/faiss_factory.py` supports four FAISS index families, chosen by `IndexConfig.kind`: `flat` (exact), `ivf_flat` (the default), `hnsw_flat` and `ivf_pq`. Built on the same 1,296 vectors of one scifact shard, they trade memory against recall:

![The four index families compared on index size per vector and recall@10 against exact search.](images/stage0_index_1_families.png)

The `ivf_pq` row needs a caveat: its product-quantization codebooks learn 256 entries per sub-vector, and 1,296 training vectors are far fewer than FAISS asks for (9,984). At this shard size its recall and its per-vector size (which includes the codebooks) are not representative of larger corpora.

### How many IVF cells?

An IVF (inverted-file) index clusters the vectors into `nlist` cells with k-means and, at query time, scans only the `nprobe` cells whose centroids are nearest the query. The requested `nlist` is 4,096, but a small shard cannot train that many centroids, so `_effective_nlist()` takes the smallest of 4,096, *n* // 39 (at least 39 training points per centroid), 4·√*n* and *n*. A scifact shard therefore gets 33 cells, of which the default `nprobe = 16` are scanned.

![Effective nlist as a function of shard size, with the scifact and trec-covid shards marked.](images/stage0_index_2_nlist.png)

### Global ids: `IndexIDMap2`

Inside each shard, FAISS numbers vectors 0 … 1,295 in insertion order, so "position 7" means a different document on every shard. Merging those positions across shards would compare unrelated numbering schemes. Every shard index is therefore wrapped:

```python
index = faiss.IndexIVFFlat(quantizer, d, nlist, metric)
...
id_index = faiss.IndexIDMap2(index)
id_index.add_with_ids(vectors, ids)   # stores the global document id
```

`search()` then returns global document ids, which the coordinator can merge across shards and compare against the benchmark's relevance judgments directly.

![Top-5 per shard for the example query: the inner index returns shard-local positions, IndexIDMap2 returns global ids.](images/stage0_index_5_idmap.png)

---

## Stage 1: encode

The encoder is `sentence-transformers/all-MiniLM-L6-v2`: WordPiece tokenization, six transformer layers, mean pooling over the token vectors, and L2 normalization. Normalization makes every vector unit length, so the indexes can use plain inner product (`metric = "ip"`) and still rank by cosine similarity.

![The query split into WordPiece tokens with their vocabulary ids.](images/stage1_encode_1_tokenize.png)

![The pooled vector before and after L2 normalization.](images/stage1_encode_4_normalize.png)

The coordinator encodes queries in micro-batches of 16 and puts each batch into a bounded queue (`maxsize = 3` by default), so the encoder can run a few batches ahead of the search without unbounded memory.

![A 16 × 384 micro-batch entering the encode queue.](images/stage1_encode_5_micro_batch.png)

One measurement shapes everything that follows: **encoding takes 5.6 of the 6.3 ms a scifact query costs end to end, 89% of query time**, on the laptop's GPU. Keep that number in mind.

---

## Stage 2: sharded search

### Fan-out

For each micro-batch, rank 0 broadcasts the batch size and then the `(16, 384)` float32 matrix to all shard ranks. Every shard runs the same search on its own documents: same algorithm, different data, which is data parallelism across MPI ranks.

![Rank 0 broadcasts the query batch to one MPI rank per shard; each shard returns its candidates.](images/stage2_search_2_broadcast.png)

### Inside a shard: IVF

The query is scored against the shard's 33 centroids, the 16 best cells are opened, and their vectors are scored exactly. For the example query on shard 1, that is 766 of 1,296 vectors (59%).

![IVF on one shard: a 2-D PCA projection of the vectors, with the probed cells highlighted, and the query–centroid scores with the nprobe cut-off.](images/stage2_search_3_ivf_probe.png)

### Inside a rank: OpenMP

Each shard rank passes the whole micro-batch to FAISS in a single call:

```python
scores, ids = index.search(query_matrix, M)   # query_matrix: (nq, 384)
```

FAISS splits the `nq` queries over its OpenMP threads, so one rank searches several queries at once. MPI ranks × OpenMP threads multiply into processing elements.

![OpenMP threads inside one rank, each taking a share of the batch's queries.](images/stage2_search_4_openmp.png)

Each shard returns its local top-*M* (default *M* = 50) as `(id, score)` pairs.

---

## Collecting the replies: collective or point-to-point

How the candidate lists travel back to rank 0 has two implementations, and the difference matters for tail latency.

![The two reply paths side by side: comm.gather() versus send/improbe.](images/stage2b_mpi_1_two_paths.png)

**Collective (default, `--timeout-s 0`).** Every rank calls `comm.gather()`. It returns on rank 0 only when all shards have contributed, so one slow shard sets the latency of every query in the batch.

![Timeline of the collective path: rank 0 blocks in gather until the slowest shard finishes.](images/stage2b_mpi_2_collective.png)

**Point-to-point with a deadline (`--timeout-s > 0`).** Shards send `(batch_id, results)` with `comm.send` on one fixed tag, and the coordinator polls each waiting shard with a matched probe until the deadline:

```python
def _gather_with_timeout(comm, shard_ranks, batch_id, timeout_s, owed):
    results, waiting = {}, set(shard_ranks)
    deadline = time.perf_counter() + timeout_s
    while waiting and time.perf_counter() < deadline:
        for rank in list(waiting):
            msg = comm.improbe(source=rank, tag=_REPLY_TAG)
            if msg is None:
                continue
            reply_batch, data = msg.recv()
            if reply_batch == batch_id:
                results[rank] = data
                waiting.discard(rank)
            else:
                owed[rank] -= 1          # late reply from an earlier batch: drop it
        if waiting:
            time.sleep(1e-5)

    for rank in waiting:
        results[rank] = None             # straggler: left out of this batch's merge
        owed[rank] += 1
    return results
```

![Timeline of the point-to-point path: rank 0 stops waiting at the deadline and merges the lists that arrived.](images/stage2b_mpi_3_deadline.png)

A shard that misses the deadline still sends its reply. MPI delivers messages from one sender on one tag in send order, so that late reply arrives ahead of the shard's next one, is recognised by its batch id, and is dropped.

![A late reply recognised by its batch id and dropped.](images/stage2b_mpi_4_late_reply.png)

Three rules keep this path correct:

1. **Never mix the two paths.** If a shard called `gather()` while rank 0 received point-to-point, the collective would have no matching call on rank 0. The MPI standard leaves that undefined; on a single host the transport may buffer the message and the program appears to work, then deadlock elsewhere.
2. **Matched probe, not `irecv`.** mpi4py's `irecv()` posts a fixed 32 KiB buffer, and a 64-query batch at *M* = 50 carries 38,400 bytes of ids and scores alone. `improbe()` + `Message.recv()` size each receive from the message.
3. **Drain, then stop.** Replies still owed are received before the stop signal is broadcast; otherwise a late shard would stay blocked in `send()` and never exit.

The design has two known gaps: a shard is never told its reply was dropped, and a shard that crashes never replies, which blocks shutdown. The recall-versus-p99 trade-off of the timeout is specified as an experiment in the repository but has **not been measured** yet; the timelines above illustrate the protocol, not measured latencies.

---

## Stage 3: merge

### A size-*k* min-heap

`merge_topk()` walks the *S* candidate lists and keeps the running top-*k* in a min-heap. The heap's root is the weakest of the *k* kept, so a candidate enters only by beating it; every other candidate costs one comparison. For the example query, 200 candidates produce 10 pushes, 7 replacements and 183 rejections.

![The heap's admission threshold over the 200 candidates of the example query.](images/stage3_merge_2_heap_trace.png)

### Each shard only needs to return *k* candidates

A common rule of thumb says each shard should return more than *k* candidates (say *M* ≥ 2*k*), so that a true top-*k* document ranked just below *k* on its shard is not lost. For an exact merge this is unnecessary. If a document is ranked *k*+1 on its own shard, that shard alone holds *k* documents that score higher, so it cannot be in the global top-*k*. Every global top-*k* document is in its own shard's top-*k*, and *M* = *k* returns exactly the same result as any larger *M*.

The measurement agrees: over all 300 scifact queries, recall@10 against exact search over the whole corpus is 0.988 at *M* = 10 and 0.988 at *M* = 50. The repository's test suite also checks this property (`test_local_top_m_equal_to_k_is_still_exact`). The remaining 1.2% is lost inside the IVF shards, which scan 16 of 33 cells, not in the merge. A larger *M* only pays off when a later stage reorders a pool wider than *k*; here the reranker reorders exactly the merged top-*k*, so the default *M* = 50 sends five times more data than the result needs.

![The merged top-10 for the example query, and recall@10 against exact search as the per-shard budget M grows.](images/stage3_merge_5_result.png)

### The parallel merge, and why it does not speed anything up here

`parallel_merge_topk()` splits the *S* lists into *T* chunks, reduces each chunk to a local top-*k* on its own thread, then merges the *T* partial results. Because top-*k* selection is associative, the result is identical for every *T*:

```python
def parallel_merge_topk(cands, k, n_threads=1):
    if n_threads <= 1 or len(cands) <= n_threads:
        return merge_topk(cands, k)
    chunk_size = max(1, (len(cands) + n_threads - 1) // n_threads)
    chunks = [cands[i : i + chunk_size] for i in range(0, len(cands), chunk_size)]
    with ThreadPoolExecutor(max_workers=len(chunks)) as ex:
        sub_results = list(ex.map(lambda c: merge_topk(c, k), chunks))
    return merge_topk(sub_results, k)
```

Two details limit what this buys. With *S* = 4 shards and the default 4 merge threads, `len(cands) <= n_threads` holds, so the function falls back to one sequential merge. And when it does run threaded, the heap loops are pure Python and hold the global interpreter lock (GIL), so the threads interleave rather than run simultaneously. The merge costs 0.03–0.05 ms per query either way, too little to matter. The strong-scaling kernel described later uses `merge_topk_batch()` instead, one vectorized NumPy sort per micro-batch.

---

## Stage 4: BM25 reranking

### Why BM25

Stage 4 needed to be *algorithmically* different from Stage 2: another ANN search over a different shard would just be more data parallelism. BM25 is lexical scoring over bags of words: sparse token counts and dictionary lookups, rather than dense float vectors and inner products. For a query *q* and document *d*:

$$\text{score}(q, d) = \sum_{t \in q} \text{idf}(t) \cdot \frac{f(t,d) \cdot (k_1 + 1)}{f(t,d) + k_1 \cdot \left(1 - b + b \cdot \frac{|d|}{\text{avgdl}}\right)}$$

with *k*₁ = 1.5, *b* = 0.75, and the non-negative (Lucene) form of IDF. Rare words carry the weight: in scifact, "macrolides" appears in 4 documents (IDF 7.05), "have" in 1,891 (IDF 1.01).

![IDF of each query term with its document frequency.](images/stage4_bm25_2_idf.png)

The reranker scores only the merged top-10, term by term:

```python
def rerank(self, query, candidate_ids, top_k):
    q_tokens = _tokenize(query)                 # re.findall(r"\w+", text.lower())
    scored = []
    for doc_id in candidate_ids:
        idx = self._id_to_idx.get(int(doc_id))
        if idx is None:
            continue
        scored.append((self._score_doc(q_tokens, idx), int(doc_id)))
    scored.sort(reverse=True)
    return [did for _, did in scored[:top_k]]
```

![Per-term BM25 contributions for the 10 merged candidates and the row totals.](images/stage4_bm25_4_score_matrix.png)

### What it changes

Stage 4 changes the order of the top-10, not the set, so recall@10 is unchanged by it. For the example query the relevant document moves from rank 8 to rank 1. That query was chosen to show a reorder; it is not typical. Over all 300 scifact queries, MRR@10 (the mean reciprocal rank of the first relevant document) rises from 0.598 to 0.630. Of the 237 queries with a relevant document in the top-10, BM25 moves it up for 57, down for 37, and leaves it in place for 143.

![The same 10 documents in dense order and in BM25 order, with the relevant document highlighted.](images/stage4_bm25_5_rerank.png)

---

## Task parallelism: the pipeline

The four stages run as a pipeline over successive micro-batches, connected by bounded queues. One thread encodes, the main thread issues every MPI call, and a third thread merges and reranks:

```python
enc_q = queue.Queue(maxsize=args.encode_queue_depth)   # default 3
res_q = queue.Queue(maxsize=args.result_queue_depth)   # default 3

def encoder_worker():                    # Stage 1
    for bid, batch in enumerate(batches):
        q_vecs, t_enc = encode(batch)
        enc_q.put((bid, batch, q_vecs, t_enc))

def merger_worker():                     # Stages 3 + 4
    while (item := res_q.get()) is not None:
        merge_rerank(*item)

# Main thread: Stage 2 (broadcast, shard search, gather)
for bid, batch in enumerate(batches):
    _, _, q_vecs, t_enc = enc_q.get()
    per_query, t_fanout, t_gather = round_trip(q_vecs, bid)
    res_q.put((bid, batch, q_vecs, per_query, t_enc, t_fanout, t_gather))
res_q.put(None)
```

At steady state the encoder works on batch *B*ᵢ₊₁ while the shards search *B*ᵢ and the merger reranks *B*ᵢ₋₁:

```
Thread-1 (Enc):    [enc B0]          [enc B1]          [enc B2]
Thread-2 (MPI):            [bcast0][gather0][bcast1][gather1][bcast2]
Thread-3 (Merge):                           [merge+rerank B0] [merge+rerank B1]
Shard ranks:                       [srch B0 (OMP)]  [srch B1 (OMP)]
```

Torch and FAISS release the GIL inside their kernels, so encoding and search genuinely overlap with the Python threads. The merge heap and the BM25 loops hold the GIL.

---

## Measuring the pipeline honestly

### Overlap is not speedup

An easy way to "measure" a pipeline is to sum the stage times and divide by the wall time. That overstates the gain: stages running side by side slow each other down, and the slower stage times inflate the sum. On the standalone driver this ratio reads 1.13×, which is above the most the pipeline could possibly gain. The honest measurement runs the same stages twice, once one batch at a time (`--schedule sequential`) and once pipelined, with the encoder warmed up and the model load outside the timer, and compares wall times.

### Results

scifact, 4 shards, 400 queries, micro-batches of 16, median of three runs (wall time for all 400 queries):

| Driver | Sequential | Pipelined | Speedup |
|---|---|---|---|
| Standalone (one process) | 2.52 s | 2.38 s | 1.06× |
| MPI (1 coordinator + 4 shard ranks) | 2.79 s | 2.89 s | 0.97× |

Pipelining takes standalone throughput from 159 to about 167 QPS. The ceiling explains why it gains so little. A pipeline hides every stage except the slowest, so its speedup is at most Σ stage / max stage = 6.3 / 5.6 = **1.12×**, and Amdahl's law gives the same bound for speeding up the other 11%. The measured 1.06× is about half of what the ceiling allows; a speedup this close to 1.0 is not significant on its own.

Under MPI the pipelined schedule is *slower*. Two mechanisms are consistent with the data: the GIL serializes the Python-heavy merge and rerank, and Open MPI's shared-memory transport waits by busy-polling, so four idle shard ranks occupy cores the coordinator's threads need. In the pipelined MPI run, encoding is 22% slower and reranking 27% slower than in the sequential one. Making waiting ranks yield their core (`OMPI_MCA_mpi_yield_when_idle=1`) raises pipelined MPI throughput by 17%, which confirms the busy-polling effect.

### Removing the bottleneck: encoder replicas

Since encoding dominates, the effective fix is data parallelism on Stage 1. With `--encoder-ranks 2`, two extra MPI ranks encode a static share of the batches on the CPU while the GPU encodes the rest. In the pipeline this raises throughput from 158 to **220 QPS, 1.39× the sequential schedule**, removing the 1.12× ceiling. Two conditions are necessary: the encode queue must hold more than three batches (at depth 3 the gain is 1.04×, because the coordinator consumes batches in order and stalls behind a slower CPU-encoded one), and waiting ranks must yield their core (without it, 1.14×). The cost is tail latency: p99 rises from 8.7 to 21.5 ms, because a CPU replica encodes a batch more slowly than the GPU.

---

## Data parallelism: strong scaling of the search

The serving path's search is too small to scale (about 0.1 ms per query on scifact), so a separate kernel measures the retrieval itself. `scripts/run_scaling.py` is a two-phase distributed IVF search on the larger *trec-covid* corpus (171,332 documents, 3,840 queries): every rank scores its slice of the centroids, an `Allgather` picks the global top-`nprobe` cells, and every rank scans those cells for its own documents. Total work and the returned results are identical for every rank count, so T(1)/T(p) is a classical strong-scaling speedup.

Speedup at *p* = 10 processing elements:

| Index | Pure OpenMP | Hybrid (2 ranks × 5 threads) | Pure MPI |
|---|---|---|---|
| IVF-SQ8 (8-bit codes, compute-dense) | 5.28× | 5.15× | 3.64× |
| IVF-Flat | 2.40× | 2.26× | 1.23× |
| Flat (exact) | 2.22× | 1.56× | 1.51× |

The limit is shared memory bandwidth. A probe measures 64 GB/s from one process, 73 GB/s from two to four, and about 111 GB/s at most: one performance core already draws almost all the bandwidth the four performance cores reach together. Uncompressed vectors are bandwidth-bound and flatten around 2.4×. IVF-SQ8 reads four times fewer bytes and does more work per byte, so it keeps scaling, near-linearly up to the four performance cores. It is still slower in absolute time: the fastest configuration overall is IVF-Flat on 10 OpenMP threads, 0.142 s per 3,840-query pass. Every curve changes slope at *p* = 5, where work starts landing on efficiency cores that macOS gives no way to avoid.

---

## Partitioning without parallel search costs throughput

Sharding is not free when the shards are searched one after another. The standalone sweep driver searches a query's shards in turn on one core, with queries encoded before the timer starts, so it measures the cost of partitioning itself. Retrieval-only throughput, median of three runs with alternating order:

| Corpus | S = 1 | S = 2 | S = 4 |
|---|---|---|---|
| scifact (5,183 docs) | 23,040 QPS | 14,741 QPS | 7,950 QPS |
| trec-covid (171,332 docs) | 7,662 QPS | 2,734 QPS | 2,518 QPS |

Throughput falls with *S* on both corpora. An earlier single run had shown a 35% gain at *S* = 2 on trec-covid; its *S* = 1 run executed first, cold, and the repeated runs do not reproduce it, so that result is withdrawn. Sharding pays when the shards are searched in parallel, as in the scaling kernel above, or when a corpus no longer fits one machine.

Recall in this sweep rises with *S* (scifact 0.966 → 0.986 → 0.998; trec-covid 0.929 → 0.964 → 0.964), but not because of sharding: `nprobe` stays fixed while each shard's `nlist` shrinks with its size, so every shard scans a larger fraction of its own index as *S* grows. The trend is a confound, not a finding.

The project's scaling model, QPS ≈ *S* / (α·ln *S* + β·RTT + γ), is fitted by least squares in its rearranged form *S*/QPS ≈ α·ln *S* + β·RTT + γ. Fitted to the median QPS of the sweep above (`scripts/fit_shard_sweep.py`), it gives α = 0.33 ms and γ = −0.002 ms for scifact (R² = 0.89), and α = 1.05 ms and γ = 0.09 ms for trec-covid (R² = 0.99). Two parameters fitted to three points will fit well almost by construction, so the R² values say little. What the coefficients do say is that α dwarfs γ. In this driver, α is not MPI coordination cost: it is the price of each extra shard's search, run one after another. The RTT coefficient β cannot be fitted at all: every run shares one network condition, so β is collinear with the intercept and the fit returns exactly 0. That is a property of the data, not a finding about networks. Recovering β needs runs under several emulated round-trip times (`scripts/wan_emulation.sh`, `run_bench.py --rtt-ms`), which have not been performed.

![What each term of the scaling model means, how each bends throughput, and why the measured sweep cannot fit it.](images/scaling_model_formula.png)

---

## Running it yourself

```bash
git clone https://github.com/richarddushime/Sharded-FAISS-Retrieval-for-Scalable-Retrieval-Augmented-Generation.git
cd Sharded-FAISS-Retrieval-for-Scalable-Retrieval-Augmented-Generation
make setup      # virtualenv + editable install
make smoke      # offline verification, under a minute
```

A walk through the stages on scifact:

```bash
python scripts/ingest_beir.py --dataset scifact --out data/scifact.jsonl
python scripts/build_index.py --input-jsonl data/scifact.jsonl \
  --out indexes/scifact/s4 --shards 4 --index-kind ivf_flat --omp-threads 4
mpirun --oversubscribe -np 5 python scripts/run_bench_mpi.py \
  --index-root indexes/scifact/s4 --shards 4 --mpi-batch 16 --use-rerank
```

Add `--schedule sequential` to get the baseline for the pipeline speedup, and `--timeout-s 0.05` to switch to the point-to-point straggler path. `--mpi-batch` sets how many queries share one broadcast/gather round, which amortizes the MPI overhead per query. On macOS, prefix FAISS commands with `OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE`: the torch and faiss-cpu wheels each ship their own OpenMP runtime, and a process that loads both crashes with more than one OpenMP thread. Docker Compose (`docker compose run --rm mpi-sim`) runs everything in Linux and avoids the issue.

---

## Limits and open work

- **One machine.** All ranks share one memory system, one GPU and ten heterogeneous cores, which bounds every speedup above. Multi-node scaling, where each rank gets its own memory bandwidth, and real network costs are not measured. A container-per-rank run over TCP on the same host shows messaging costs about 12% of the speedup at four ranks (1.78× versus 2.02× with shared memory).
- **The straggler trade-off is unmeasured.** The timeout path is implemented and specified as an experiment; the recall-versus-p99 curve is not yet recorded, and a crashed shard still blocks shutdown.
- **No WAN measurements.** The RTT term of the scaling model needs runs under emulated network latency.
- **Corpus size.** Nothing beyond 171,332 documents was attempted; the offline build holds the whole corpus in memory.

---

## Takeaways

**Data parallelism and task parallelism are different things.** Data parallelism runs the same algorithm on different data: the shard ranks and the OpenMP threads. Task parallelism runs different algorithms at the same time: a transformer, an IVF scan, a heap merge and BM25, each on a different micro-batch. Running the same search on more shards is still data parallelism.

**An exact top-*k* merge needs only *k* candidates per shard.** Asking for more costs communication and buys no recall unless a later stage reorders a wider pool.

**Measure the speedup, not the overlap.** Run the same stages sequentially and pipelined, compare wall times, and compare the result with Σ stage / max stage. Here that bound was 1.12×, and the pipeline got 1.06×.

**Find the dominant stage before parallelizing the rest.** With encoding at 89% of query time, a faster search barely moves end-to-end throughput; a second and third encoder raised it by 1.39×.

**Know what your hardware shares.** On one laptop, memory bandwidth decides which indexes scale. IVF-SQ8 reaches 5.3× on ten cores and uncompressed vectors stall near 2.4×.

---

*All figures come from the BEIR scifact corpus and are regenerated by `Articles/make_stage_images.py`; the performance numbers come from `results/raw/` and are described in the project report (`paper/main.tex`).*

**Tags:** `#HPC` `#RAG` `#FAISS` `#MPI` `#OpenMP` `#Python` `#VectorSearch` `#DistributedSystems`
