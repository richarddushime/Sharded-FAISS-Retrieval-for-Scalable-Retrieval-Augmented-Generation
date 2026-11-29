<!--
Substack publishing notes (not rendered):
- Title (also the email subject): Sharding vector search for RAG: what actually gets faster?
- Subtitle (also the inbox preview, keep it 6–10 words): What actually gets faster when you split a FAISS index
- SEO description (Settings > SEO, differs from the subtitle): Experiments with FAISS, MPI and OpenMP on what improves retrieval performance, how exact results are preserved, and what limits scaling.
- The first image (findings_at_a_glance.png) becomes the thumbnail and social preview.
- Insert Substack's Subscribe button where the comments below say so.
- Upload each image from Articles/images/ (relative paths do not upload). Send yourself a test email and check the mobile view before publishing.
-->

# Sharding vector search for RAG: what actually gets faster?

*What actually gets faster when you split a FAISS index*

---

Every answer a [RAG](https://arxiv.org/abs/2005.11401) system gives starts with a search: the question becomes an embedding, and the system looks for the most relevant passages in its collection. As the collection grows, that search has to stay fast and accurate.

The usual way to scale it is **sharding**: split the collection, give each piece its own index, search the shards in parallel and merge the results. MPI coordinates the searches across processes; OpenMP parallelises the work inside each one. It looks like a free speedup. But does it actually make retrieval faster? What happens when the processes share one memory system? And what changes when the shards live on different machines?

I tested this with FAISS, MPI and OpenMP. Four findings emerged:

- **Sharding is about capacity first.** Searched one after another, more shards *lowered* throughput. Splitting only helps when the shards are searched in parallel, or when one machine can no longer hold the index.
- **Distributed search can preserve the single-index result.** A two-phase IVF design returned the same candidates and scores as the equivalent single-process IVF search.
- **Memory bandwidth became the main limit on one machine.** On ten processing elements, uncompressed vectors reached a 2.4× speedup and 8-bit vectors 5.3×, yet the 8-bit search still took longer.
- **Vector search is not always the bottleneck.** Encoding the question took 89% of the per-query time. Parallelising that stage made the whole pipeline 1.39× faster.

Everything was measured on one Apple M4 MacBook Air; multi-node runs are the next step. The code, data and a 15-page report are [open source](https://github.com/richarddushime/Sharded-FAISS-Retrieval-for-Scalable-Retrieval-Augmented-Generation).

![Four findings at a glance: throughput falls as shards are searched one after another; the merged top-k equals the single-index top-k; on ten cores, speedup stops at 2.4× for float vectors and reaches 5.3× for 8-bit codes; encoding takes 89% of query time.](images/findings_at_a_glance.png)
*The four findings, each drawn from the project's committed measurements.*

<!-- Substack: insert a Subscribe button here. -->

## What I built

[FAISS](https://arxiv.org/abs/2401.08281), Meta's similarity-search library, returns the *k* stored vectors closest to a query. Done exactly on the trec-covid corpus from the [BEIR benchmark](https://arxiv.org/abs/2104.08663) (171,332 papers as 384-dimensional vectors), one question costs about 66 million multiply-adds and 263 MB of memory reads. My system splits the corpus into shards with their own FAISS indexes and searches them all at once, with three layers of parallelism:

![The full system: an offline build embeds the corpus and splits it into shard indexes; one MPI rank per shard searches with OpenMP threads; rank 0 runs encode, search, merge and rerank as a pipeline over micro-batches.](images/system_overview.png)
*The offline build on the left, one MPI process per shard on top, the coordinator's four-stage pipeline at the bottom.*

- **A pipeline:** encode, search, merge and rerank run on separate threads, each on a different batch of questions.
- **MPI processes:** each owns one shard and searches it.
- **OpenMP threads:** inside each process, FAISS splits a batch of questions across cores.

Document *j* goes to shard *j* mod *S*. Full vector databases such as [Milvus](https://www.cs.purdue.edu/homes/csjgwang/pubs/SIGMOD21_Milvus.pdf) handle sharding for you, and [Pyramid](https://arxiv.org/abs/1906.10602) groups similar vectors so a question visits fewer partitions, at the risk of [badly imbalanced shards](https://arxiv.org/abs/2403.01797). Hashing keeps shards balanced and the merge exact, at the price of every question visiting every shard.

## Where this fits: edge and cloud

Organisations building RAG chatbots rarely keep their documents in one place: some live in the cloud, some at the edge, some can't leave the building. A sharded design maps onto that directly.

![Deployment sketch: a chatbot user and the coordinator on the edge, a branch-office shard whose documents stay on site, and three cloud VMs each searching one shard; question vectors go out, top-k ids and scores come back, and a late reply is dropped at the deadline.](images/edge_cloud.png)
*The coordinator sits near the user; the shards sit wherever the documents are.*

**This is a proposed architecture, not a measured one:** every benchmark here ran on one machine, with no real network. In such a deployment, each site searches only its own shard; a question travels as 1.5 KB and each site returns its top results at 12 bytes each. The merge adds no error of its own. An optional deadline keeps a slow site from stalling every answer, but then the result is no longer guaranteed to be the exact global top-k.

Research is heading the same way: [EdgeRAG](https://arxiv.org/abs/2412.21023) fits RAG indexes onto edge devices, while [EACO-RAG](https://arxiv.org/abs/2410.20299) and [DGRAG](https://arxiv.org/abs/2505.19847) route questions between edge and cloud. Real sites will also hold different kinds of documents in different amounts, the non-IID problem known from [federated learning](https://arxiv.org/abs/1602.05629).

## Four ways to search a vector index

The index type decides how much of the corpus each question touches. I implemented the four main FAISS families:

![The same 320 points and the same question searched four ways: Flat scores every point; IVF scans only the 2 nearest of 8 cells; HNSW walks a neighbour graph and computes 62 distances; PQ compares points snapped to a grid of compressed codes.](images/index_families_how.png)
*The same points and the same question, searched four ways by real FAISS indexes.*

- **Flat** compares the question with every vector: exact, and my reference for recall.
- **IVF** groups vectors into k-means cells and scans only the `nprobe` nearest, about `nprobe / nlist` of the vectors if the cells are balanced.
- **[HNSW](https://arxiv.org/abs/1603.09320)** walks a graph of near neighbours: few distance computations, but every vector stores its links.
- **[PQ](https://doi.org/10.1109/TPAMI.2010.57)** compresses each vector into short codes: far less memory, lower accuracy.

On a real 1,296-vector shard, IVF-Flat and HNSW kept Recall@10 at 0.98, while IVF-PQ was four times smaller but fell to 0.71, partly because so few vectors can't train good codebooks. I chose **IVF-Flat**: its cost is one explicit ratio I can reason about and measure. The scaling study adds **IVF-SQ8**, which stores each dimension as one byte instead of four. On trec-covid, IVF probes 16 of 1,655 cells, about 1% of the corpus, which still streams about 2.5 MB from memory per question.

## How I measured

- **Machine:** Apple M4 MacBook Air, 16 GB, 4 performance + 6 efficiency cores; the encoder runs on its GPU, the search in CPU processes.
- **Software and data:** FAISS 1.13.2, Open MPI 5.0.9 with mpi4py 4.1.1; BEIR scifact (5,183 abstracts) and trec-covid.
- **Configurations:** pure OpenMP (1 process × *p* threads), pure MPI (*p* processes) and hybrid (2 processes × *p*/2 threads), for *p* = 1 to 10 **processing elements (PEs)**, the cores doing search work.
- **Repetitions:** medians of repeated runs after a warm-up, with cool-downs because the fanless laptop throttles.

**Speedup** is T(1) ÷ T(*p*), against one process with one thread; **throughput** is questions per second (QPS); **time to solution** is how long the whole workload takes.

## Does splitting the index help on its own?

First, a simpler question: if I split the corpus into *S* shards and search them one after another, does anything get faster? The project's scaling model says:

**QPS ≈ S / (α · ln S + β · RTT + γ)**

The *S* on top is the ideal case, where *S* shards share the work perfectly; the denominator holds the costs: coordination (α), network round trips (β) and a fixed cost per query (γ). I use it as an empirical fit, not a law. The measurements, retrieval only:

- **scifact:** 23,040 → 14,741 → 7,950 QPS for 1, 2 and 4 shards.
- **trec-covid:** 7,662 → 2,734 → 2,518 QPS.

Every extra shard *lowered* throughput: each adds a FAISS call, and with fewer cells per shard each question scans a bigger share of it. In this sequential sweep the fitted α (0.33 and 1.05 ms) simply absorbs that extra cost, and β is zero only because every run shared one machine. **Sharding is a capacity tool, not a speed tool;** it pays only when shards are searched at the same time.

## A speedup that changes the answer isn't a speedup

My first parallel design gave every process its own index and cluster centres. It parallelised nicely, but **Recall@10 fell from 0.95 to 0.80** at eight processes, because each process made its own approximations.

The fix is a two-phase search. One set of cluster centres is trained on the whole corpus and split across processes; each process scores its slice, an `Allgather` makes every process agree on which cells to open, each scans only its own documents in those cells, and the partial top-k lists are merged. The work stays the same at every process count, and over 3,840 questions the scores are **identical to plain single-process FAISS IVF**. IVF itself is still approximate; exact Flat search remains the reference for recall.

Why is merging local top-k lists enough? A document ranked below *k* on its own shard can't be in the global top-k, because *k* documents on that shard already beat it. If shard 1 returns 0.99, 0.92, 0.87 and shard 2 returns 0.97, 0.94, 0.80, the global top-3 is 0.99, 0.97, 0.94.

Only after that did I trust any speedup number.

## The result: 5.3×, and a wall at 2.4×

![Strong-scaling speedup and efficiency for IVF-SQ8, IVF-Flat and exact Flat search under pure OpenMP, pure MPI and hybrid, from 1 to 10 processing elements.](images/paper_fig10_speedup_curves.png)
*Speedup (top) and efficiency (bottom) on trec-covid, 3,840 questions, median of five timed passes.*

- **IVF-SQ8 (8-bit): 5.3×** with threads, 5.2× hybrid, 3.6× with processes.
- **IVF-Flat (floats): 2.4×**, and no more.

Memory bandwidth became the main constraint. A probe streaming data through the same FAISS kernel measured **64 GB/s** for one process and only 73 GB/s for two to four together, so extra cores have little left to read with. That matches [Kuffo and Boncz](https://arxiv.org/abs/2505.07621), who find vector search memory-bound in many settings, and a [roofline](https://doi.org/10.1145/1498765.1498785) estimate puts IVF-Flat at 74–83% of the measured memory ceiling. Decoding 8-bit codes costs 7.9× more per element, so IVF-SQ8 is compute-bound and keeps scaling.

Then the twist: **the 8-bit version is still twice as slow**, 0.285 s against 0.142 s for a full pass. A better speedup curve is not a faster system; time to solution decides.

In these single-machine runs, threads also beat processes (OpenMP ≥ hybrid ≥ MPI at 10 PEs), and the curves flatten around five PEs, possibly where the efficiency cores join; macOS can't pin threads to confirm it.

## The plot twist: 89% of the time wasn't search

On scifact, measured as average per-query stage time in the sequential pipeline, encoding a question on the GPU takes **5.6 ms of 6.3 ms**. The search itself takes under 0.1 ms.

A pipeline can only hide the stages that aren't the slowest, so its best case is 6.3 / 5.6 = **1.12×**: Amdahl's law. Measured: 1.06× in one process and 0.97× under MPI, where idle processes spin on the cores the pipeline needs; letting them yield won back 17%. Google's [RAGO](https://arxiv.org/abs/2503.14649) study sees the same shifting bottlenecks in RAG serving.

The fix was to parallelise the slow stage: two extra MPI processes encode some batches on the CPU while the GPU encodes the rest. Throughput rose from **158 to 220 QPS, 1.39×**, as long as the encode queue holds more than 3 batches and idle processes yield. The price is tail latency: p99 rose from 8.7 to 21.5 ms. [PipeRAG](https://arxiv.org/abs/2403.05676) applies the same overlapping idea to retrieval and generation.

## Three performance results I learned not to trust

1. **A 35% speedup that was a cold start.** One run showed two shards beating one; the one-shard run had gone first, on a cold machine. Repeated in alternating order, the gain vanished, so I withdrew it.
2. **A metric that flattered my pipeline.** Summing stage times over wall time said 1.13–1.19×; measured against a sequential run, it was 1.06× and 0.97×.
3. **Timers around the wrong work.** Model loading and recall computation sat inside the timer at first.

MPI had traps too: mpi4py's `irecv()` without a buffer accepts at most 32,768 bytes (I tested it), less than a 38.6 KB batch of results, so I switched to matched probes (`improbe()`); and a `gather()` that rank 0 never calls makes an erroneous program, even when it completes on one machine.

These are small versions of a problem I care about well beyond performance: the gap between what a number measures and what we mean by it, the same gap that makes machine-learning evaluation hard.

## What I'd tell anyone sharding a vector index

Distributing work does not automatically make a system faster. First find where the time goes, then the resource that limits scaling, and only then choose threads, processes or machines.

![Decision guide: partition across nodes if the index does not fit in memory; otherwise speed up the dominant stage first; distribute across nodes only if one node's memory bandwidth is saturated; otherwise use threads.](images/paper_fig12_decision_guide.png)
*The decision guide I ended up with.*

1. **Shard for capacity first:** if the index doesn't fit, you must split it.
2. **Fix the dominant stage before parallelising anything else.**
3. **Add machines when memory capacity or bandwidth limits you;** each brings its own memory bus.
4. **Otherwise start with threads;** here OpenMP generally beat pure MPI.
5. **Judge compression by time to solution,** not by the speedup curve.
6. **Make the parallel version return the sequential answer before you time it.**

## What's next

Next comes the edge-and-cloud setup sketched earlier, with three cloud VMs as shard sites and the M4 as coordinator, to test whether MPI overtakes threads once each process has its own memory bus. After that: **an encoder on every shard**, since encoding is 89% of a query; routing questions only to the shards likely to answer them; and placing shards across Kubernetes clusters. And because recall here measures agreement with exact search, not whether the passages support a correct answer, I want to connect the two through BEIR's relevance judgments and user feedback: does the system do what we meant, not only what we measured?

The next experiment is ready. When the numbers are in, they'll be the next post, so subscribe if you want them in your inbox.

<!-- Substack: insert a Subscribe button here. -->

## About me

I'm Richard Dushime, an MSc Data Science student at the University of Messina. I built this project for the High Performance Computing course, supervised by Prof. Salvatore Distefano.

Alongside it, I'm a research intern at the Future Computing Research Laboratory (FCRLab), working on Kubernetes multi-cluster orchestration across cloud and edge. I also contribute to FORRT's open-science chatbot, where I work on the feedback pipeline that collects user evaluations of its answers. The thread running through all of it is the gap between what we measure and what we mean: in search performance, in retrieval quality, and in how machine-learning systems learn from feedback. I'm always happy to exchange ideas.

- **Code, data and report:** [github.com/richarddushime/Sharded-FAISS-Retrieval-for-Scalable-Retrieval-Augmented-Generation](https://github.com/richarddushime/Sharded-FAISS-Retrieval-for-Scalable-Retrieval-Augmented-Generation)
- **Website:** [richarddushime.netlify.app](https://richarddushime.netlify.app)
- **LinkedIn:** [linkedin.com/in/richard-dushime](https://www.linkedin.com/in/richard-dushime)

Have you hit the same wall with your own retrieval stack? Reply to this email or leave a comment; I'd like to hear how you got past it.

<!-- Substack: insert a Share button here. -->

---

## References

1. Lewis, P. et al. (2020). Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks. *NeurIPS*. [arXiv:2005.11401](https://arxiv.org/abs/2005.11401)
2. Douze, M. et al. (2024). The Faiss Library. [arXiv:2401.08281](https://arxiv.org/abs/2401.08281)
3. Thakur, N. et al. (2021). BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models. *NeurIPS Datasets and Benchmarks*. [arXiv:2104.08663](https://arxiv.org/abs/2104.08663)
4. Wang, J. et al. (2021). Milvus: A Purpose-Built Vector Data Management System. *SIGMOD*. [PDF](https://www.cs.purdue.edu/homes/csjgwang/pubs/SIGMOD21_Milvus.pdf)
5. Deng, S. et al. (2019). Pyramid: A General Framework for Distributed Similarity Search. *IEEE BigData*. [arXiv:1906.10602](https://arxiv.org/abs/1906.10602)
6. Gottesbüren, L., Dhulipala, L., Jayaram, R. & Łącki, J. (2024). Unleashing Graph Partitioning for Large-Scale Nearest Neighbor Search. *PVLDB* 18. [arXiv:2403.01797](https://arxiv.org/abs/2403.01797)
7. Seemakhupt, K., Liu, S. & Khan, S. (2024). EdgeRAG: Online-Indexed RAG for Edge Devices. [arXiv:2412.21023](https://arxiv.org/abs/2412.21023)
8. Li, J. et al. (2024). EACO-RAG: Towards Distributed Tiered LLM Deployment using Edge-Assisted and Collaborative RAG with Adaptive Knowledge Update. [arXiv:2410.20299](https://arxiv.org/abs/2410.20299)
9. Zhou et al. (2025). DGRAG: Distributed Graph-based Retrieval-Augmented Generation in Edge-Cloud Systems. [arXiv:2505.19847](https://arxiv.org/abs/2505.19847)
10. McMahan, B. et al. (2017). Communication-Efficient Learning of Deep Networks from Decentralized Data. *AISTATS*. [arXiv:1602.05629](https://arxiv.org/abs/1602.05629)
11. Malkov, Y. A. & Yashunin, D. A. (2020). Efficient and Robust Approximate Nearest Neighbor Search Using Hierarchical Navigable Small World Graphs. *IEEE TPAMI*. [arXiv:1603.09320](https://arxiv.org/abs/1603.09320)
12. Jégou, H., Douze, M. & Schmid, C. (2011). Product Quantization for Nearest Neighbor Search. *IEEE TPAMI* 33(1). [doi:10.1109/TPAMI.2010.57](https://doi.org/10.1109/TPAMI.2010.57)
13. Kuffo, L. & Boncz, P. (2025). Bang for the Buck: Vector Search on Cloud CPUs. *DaMoN*. [arXiv:2505.07621](https://arxiv.org/abs/2505.07621)
14. Williams, S., Waterman, A. & Patterson, D. (2009). Roofline: An Insightful Visual Performance Model for Multicore Architectures. *Communications of the ACM* 52(4). [doi:10.1145/1498765.1498785](https://doi.org/10.1145/1498765.1498785)
15. Jiang, W. et al. (2025). RAGO: Systematic Performance Optimization for Retrieval-Augmented Generation Serving. *ISCA*. [arXiv:2503.14649](https://arxiv.org/abs/2503.14649)
16. Jiang, W. et al. (2025). PipeRAG: Fast Retrieval-Augmented Generation via Adaptive Pipeline Parallelism. *KDD*. [arXiv:2403.05676](https://arxiv.org/abs/2403.05676)
