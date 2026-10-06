# This project, explained like you're new to all of it

No jargon left unexplained. If you already know what "MPI" or "recall@k" means,
the [README](../README.md) and [proposal](../paper/proposal.tex) will be faster reads.
This doc is for everyone else — start here, end up able to follow the real docs.

---

## 1. The problem, in one picture

Imagine an AI assistant that has to answer questions using a giant pile of documents —
research papers, articles, whatever. It can't memorize all of them, so every time you
ask something, it first **looks things up**, then writes an answer using what it found.
That "look things up first" step is called **RAG** (Retrieval-Augmented Generation) —
like an open-book exam instead of one from memory.

```mermaid
flowchart LR
  Q["🧑 You ask:\n'What is HPC?'"] --> L["📚 Look it up\nin the document pile"]
  L --> W["✍️ Write an answer\nusing what was found"]
  W --> A["✅ Answer"]
```

This project is entirely about making the **"look it up"** step fast, even when the
document pile is huge — millions of documents — by splitting the work across many
computers at once. That's it. Everything else in this doc is detail on *how*.

---

## 2. Turning words into "closeness" — vectors

To search by *meaning* (not just by matching exact words), every document gets turned
into a list of numbers — a **vector** — such that documents with similar meaning end up
as numbers that are close together. Think of it like plotting every document as a dot on
a map, where similar topics land near each other:

```mermaid
flowchart LR
  subgraph animals["Close together — similar meaning"]
    direction LR
    dog((dog)) --- puppy((puppy)) --- wolf((wolf))
  end
  subgraph food["A different neighborhood entirely"]
    direction LR
    pizza((pizza)) --- burger((burger))
  end
```

Searching then just means: turn the *question* into a dot on the same map, and find the
nearest dots. That nearest-neighbor search is done by a library called **FAISS**
(Facebook AI Similarity Search) — it's very good at finding "which of these million dots
is closest to my dot" fast.

---

## 3. Why not just search everything on one computer?

You could put all the documents' dots on one computer and search them one at a time.
It works, but it doesn't scale — more documents means more waiting, and one computer
only has so much memory and so many processor cores. So instead, we **split the pile**
into pieces (called **shards**) and give each piece to a different computer:

```mermaid
flowchart TB
  subgraph before["Before: one library, one computer"]
    B["📚 1,000,000 documents\non a single shelf"]
  end
```

```mermaid
flowchart LR
  A["📚 Shard A\n250,000 docs\nComputer 1"]
  Bx["📚 Shard B\n250,000 docs\nComputer 2"]
  C["📚 Shard C\n250,000 docs\nComputer 3"]
  D["📚 Shard D\n250,000 docs\nComputer 4"]
```

Now a search means: ask *every* shard's computer to search its own (smaller, faster)
pile at the same time, then combine their answers. This "same job, split across
computers, running at the same time" pattern is called **data parallelism** — every
computer runs the *identical* search, just on a different slice of data.

```mermaid
flowchart LR
  W1["Computer 1:\nsearch shard A"]
  W2["Computer 2:\nsearch shard B"]
  W3["Computer 3:\nsearch shard C"]
```

---

## 4. The other kind of "at the same time" — task parallelism

There's a second, different way to make things faster: instead of many workers doing
the *same* job on different data, you have an **assembly line** where each worker does a
*different* job, and multiple questions flow through it at once — while worker 2 is
searching for question #5, worker 1 is already reading question #6.

This project's assembly line has 4 stations, and — this matters for the "is this real
parallelism" question — **each one runs a genuinely different kind of computation**, not
just a copy of the same step:

```mermaid
flowchart LR
  A["1. Encode\n(neural network reads\nthe question)"] --> B["2. Search\n(FAISS finds\nnearest neighbors)"]
  B --> C["3. Merge\n(combine each shard's\nbest answers)"]
  C --> D["4. Double-check\n(BM25: a completely\ndifferent, keyword-based\nscoring method)"]
```

| Stage | What it actually computes | Why it's a *different* kind of work |
|---|---|---|
| Encode | A neural network reads your question | Matrix multiplication, floating-point math |
| Search | FAISS walks a search-index structure | Graph/cluster traversal, distance math |
| Merge | Combine every shard's short-list | Comparing and sorting numbers (a heap) |
| Double-check | BM25 re-scores using word-matching | Counting words, no vectors at all |

Why bother double-checking with BM25 (word-matching) *after* the vector search already
ran? Because vector search and word search make different mistakes — vector search can
miss an exact keyword match if the wording is unusual, and word search misses paraphrases.
Combining both catches more of what you actually meant.

**This project deliberately combines both kinds of "at the same time"**: the shards
running the *same* search on *different* data (data parallelism), and the 4-station
assembly line running *different* computations on overlapping questions (task
parallelism) — at the same time, layered on top of each other.

---

## 5. Two different "at the same time," at two different distances

There's one more distinction worth knowing, because the project uses two totally
different tools for it:

- **Between separate computers** (e.g. shard A's computer talking to shard B's computer):
  they don't share memory, so they talk by sending messages over the network. The tool
  for this is called **MPI** (Message Passing Interface) — think of it as a very fast,
  structured walkie-talkie system between machines.
- **Within one computer**, between its own processor cores: they *do* share memory, so
  they can just split work directly without sending messages. The tool for this is
  **OpenMP** — think of it as one computer's cores dividing up a task among themselves.

```mermaid
flowchart TB
  subgraph M1["Computer 1 (one shard)"]
    direction LR
    t1((core)) --- t2((core)) --- t3((core))
  end
  subgraph M2["Computer 2 (another shard)"]
    direction LR
    t4((core)) --- t5((core))
  end
  M1 <-->|"MPI\n(network message)"| M2
```

*Inside* each box: OpenMP, cores sharing memory directly, no networking needed.
*Between* boxes: MPI, sending messages, because there's no shared memory across machines.

This project uses **both at once** — MPI between shard computers, OpenMP inside each
one (FAISS itself uses OpenMP internally when it searches a batch of questions) — which
satisfies a specific requirement of the HPC course this was built for: combine inter-node
and intra-node parallelism, not just one or the other.

---

## 6. Putting it all together: one question's journey

```mermaid
flowchart LR
  Q["🧑 Question"] --> E["Encode\n(turn into a vector)"]
  E --> F{"Send to\nevery shard\n(MPI)"}
  F --> S1["Shard 1\nsearches\n(OpenMP inside)"]
  F --> S2["Shard 2\nsearches"]
  F --> S3["Shard 3\nsearches"]
  S1 --> M["Merge:\nkeep the best\nacross all shards"]
  S2 --> M
  S3 --> M
  M --> R["Double-check\nwith BM25"]
  R --> A["✅ Final top answers"]
```

---

## 7. How do we know it's actually good? Three numbers

- **Recall@10** — of the true 10 best documents, how many did we actually find?
  `1.0` = perfect, `0.5` = we only found half of them. Splitting into shards *can* hurt
  this, because a shard might not send back a document that would've made the global
  top 10 if you'd searched the whole thing at once.
- **p99 latency** — the "almost worst case" response time. Not the average — the time
  such that 99 out of 100 questions were answered *at least that fast*. This is what
  matters for "did the user notice a slow answer," not the average.
- **QPS** (queries per second) — how many questions the whole system can answer per
  second. The throughput number.

These three trade off against each other. Want better recall? Ask more shards, or make
each shard return a bigger shortlist — but that's more network traffic and more work to
merge, which costs latency and QPS. There's no free lunch; the point of this project is
to measure that trade-off honestly instead of assuming it away.

---

## 8. From zero to a real answer — what actually happens, step by step

This mirrors the real commands in the [README](../README.md); here's what each one
*means* before you look at the flags.

**Step 1 — Get real documents to search.**
Instead of made-up text, this project pulls a real, published benchmark dataset (from a
collection called **BEIR**) that comes with real questions and a real answer key (which
documents are actually relevant to which questions) — so recall@10 can be checked
against ground truth, not just guessed at.
```bash
python scripts/ingest_beir.py --dataset scifact --out data/scifact.jsonl
```

**Step 2 — Turn every document into a vector, and split into shards.**
Each document's text goes through the encoder (the neural network from step 4 of the
pipeline above) and gets a vector; documents are then divided into shard folders, and a
FAISS search-index is built for each shard, in parallel (data parallelism, at build time
this time, not query time).
```bash
python scripts/build_index.py --input-jsonl data/scifact.jsonl \
  --out indexes/scifact/s4 --shards 4 --index-kind ivf_flat
```

**Step 3 — Ask it questions and measure.**
This runs the full pipeline from Section 6 above — encode, fan out over MPI, search each
shard (OpenMP inside), merge, double-check with BM25 — timing every stage, and checking
each answer against the real answer key from the BEIR dataset.
```bash
python scripts/run_bench_mpi.py --index-root indexes/scifact/s4 --shards 4 --use-rerank
```

That's the whole loop. Everything else in the project (the dashboard, the Docker/Kubernetes
setup, the WAN-emulation scripts) exists to make that loop easier to run, watch, or scale up.

---

## 9. What we actually found

Real measurements, not estimates — run on the `scifact` BEIR dataset (5,183 real
documents, 200 real test questions):

| Shards | Recall@10 | Speed (QPS) |
|---|---|---|
| 1 | 0.966 | 1,589 |
| 2 | 0.986 | 1,535 |
| 4 | 0.998 | 1,445 |

The interesting part: **recall actually changed as we added shards**, instead of just
sitting at a perfect 1.000 the whole time (which is what an earlier, made-up test corpus
showed — too easy to be informative). That's a real signal that splitting the corpus
changes what the system finds, which is exactly the trade-off this project exists to
measure.

But notice the speed column: adding shards made the system **slower**, not faster. That
is the honest headline at this size. Splitting 5,183 documents divides a search step that
already costs about 0.04 milliseconds, while adding coordination work that costs more than
that. You cannot win by dividing something that was never the expensive part.

**So we ran it again on a corpus 33× larger** — the full `trec-covid` benchmark, 171,332
medical abstracts — three times per shard count, alternating the order of the runs:

| Shards | Recall@10 | Speed (QPS, median of 3) | Search time per query (all shards) |
|---|---|---|---|
| 1 | 0.929 | 7,662 | 0.115 ms |
| 2 | 0.963 | 2,734 | 0.344 ms |
| 4 | 0.964 | 2,518 | 0.363 ms |

Same direction as the small corpus: more shards, slower. This benchmark searches the shards
of a query one after another on a single core, so splitting the corpus only adds search calls
(and, with the index parameters used, more vectors examined). A single earlier run had
suggested the opposite — two shards 35% faster than one — but its one-shard configuration ran
first, cold, and measured search at 0.687 ms; repeated runs measure 0.115 ms and the gain
disappears. One of the three repeated one-shard runs was itself 2× slower than the other
two, which is what happens when the operating system places the only search thread on one
of the laptop's slow efficiency cores.

**Where sharding does pay: searching the shards in parallel.** The strong-scaling study
(`scripts/run_scaling_sweep.sh`) answers a fixed set of 3,840 queries over the full corpus
with up to ten processing elements — pure OpenMP threads, pure MPI ranks, or a mix:

| Index | Pure OpenMP | Hybrid (2 ranks × 5 threads) | Pure MPI |
|---|---|---|---|
| IVF-SQ8 (8-bit compressed vectors) | 5.3× | 5.2× | 3.6× |
| IVF-Flat (uncompressed) | 2.4× | 2.3× | 1.2× |

Compressed vectors scale almost linearly up to the four fast cores; uncompressed vectors hit
the laptop's memory bandwidth almost immediately — one core already pulls 64 of the 73 GB/s
the four fast cores can share. More MPI ranks on one machine cannot add memory bandwidth;
more machines could. The details are in [single_machine_limits.md](single_machine_limits.md).

**Does the task parallelism from Section 4 help?** Measured properly — the same stages run
once one-after-another and once pipelined, three times each — pipelining gives **1.06×**.
That is close to the best it could ever give here: encoding the question takes 89% of the
time (it runs on the GPU), and a pipeline can only hide the other 11%, so the ceiling is
1.12×. Under MPI the pipelined version is even slightly slower (0.97×), because the waiting
shard processes keep their cores busy and the Python threads compete for the interpreter.
Earlier "overlap savings" figures (1.03×–1.13×) overstated the gain: they counted the
slow-down of stages running side by side as if it were time saved.

---

## 10. Watching it happen: the dashboard

There's a small web page (`dashboard/`) that shows this whole system as live-updating
charts — throughput, latency, recall, and a control panel with sliders for the tuning
knobs mentioned above (how many shards to ask, how big a shortlist each shard returns,
how long to wait for a slow shard before giving up).

One honest caveat, explained on the dashboard's own page: this project doesn't have a
server running around the clock, so the "live" charts are a **simulation** seeded from
real measurements — clearly labeled as such — while the "QPS vs. shard count" and
"memory usage" charts are real numbers read straight from actual benchmark runs on disk.

```mermaid
flowchart LR
  Real["📊 Real charts\n(from actual\nbenchmark files)"]
  Sim["🎛️ Simulated charts\n(seeded from real data,\nreacts to your sliders)"]
  You["🧑 You, moving\na slider"]
  You --> Sim
```

---

## 11. What's still missing

Being upfront about the gaps, in plain terms:

- **Real separate computers**: everything here ran on one machine. There are two container
  setups, including one that puts each shard in its own container talking only over the
  network — but they still share a single kernel and the traffic never leaves the host.
  Nothing here demonstrates behaviour across a real cluster.
- **Network delay**: following from the above, no result covers what happens when shards are
  milliseconds apart instead of microseconds. The project can *simulate* this
  (`wan_emulation.sh`) but the runs have not been done.
- **How many measurements**: every number above comes from a **single run** with no warm-up,
  so there is no sense of how much they would vary on a re-run. One artifact of this is
  visible in the results: the encoding time jumps around between shard counts in a way the
  system has no mechanism to produce.
- **Only three shard counts, two corpora**: 1, 2 and 4 shards on two datasets is too coarse
  to draw a curve through, which is why the turning point above is bounded rather than
  located.
- **A quality measurement we deliberately do not report**: recall appears to improve as
  shards are added, but the sweep changes two other things at the same time, so that trend
  cannot be attributed to sharding and is left out rather than reported.
- **Different search-index types**: FAISS supports four strategies here (the project uses
  one, "IVF"); comparing them is built but not run.
- **One client**: questions arrive from a single driver program, not from many users at
  once, so real multi-user throughput is not established.

All of these are tracked in [`docs/implementation.md`](implementation.md) under Limitations
and Future work, alongside everything that *is* done.

---

## 12. Glossary — every term used above, in one place

| Term | Plain-English meaning |
|---|---|
| RAG | "Look it up, then answer" — AI retrieves documents before writing a response |
| Vector / embedding | A document or question turned into a list of numbers, positioned so similar meanings end up close together |
| FAISS | The library that finds the nearest vectors to a given vector, fast |
| Shard | One slice of the document pile, with its own search-index, usually on its own computer |
| Data parallelism | Many workers doing the *identical* job on *different* data at the same time |
| Task parallelism | Many workers doing *different* jobs, assembly-line style, on overlapping work at the same time |
| MPI | How separate computers send each other messages (no shared memory) |
| OpenMP | How cores *inside one computer* split up work (they do share memory) |
| Merge | Combining every shard's short-list of candidates into one final ranked list |
| BM25 | A keyword-matching scoring method, used here as a second opinion after the vector search |
| Recall@10 | Of the true 10 best answers, how many did the system actually find |
| p99 latency | The response time that 99% of questions were answered at least as fast as |
| QPS | Questions answered per second — throughput |
| BEIR | A published collection of real search benchmarks (real documents, real questions, real answer keys) |
| Straggler | A shard that's responding unusually slowly on a given question |
| Control plane | The tunable settings (how many shards to ask, shortlist size, timeout) |

---

## 13. Bonus: how would we actually *compare* FAISS's different search strategies?

Section 11 listed this as one of the "still missing" pieces: FAISS can organize and search
the document pile a few different ways, this project currently only uses one of them
("IVF"), and lining them up against each other hasn't been done yet. Here's what each
strategy actually *is*, in plain terms, and exactly what building that comparison would
take — the pieces already exist in the code, they just haven't been wired together into
one sweep yet.

### The four strategies, as librarian analogies

- **Flat** — the librarian checks *every single book*, one at a time. Always finds the
  exact right answer — this project already uses it as the "gold" answer key that
  recall@10 is checked against (Section 7). Slow once the pile gets big; it's the
  "before" library from Section 3.
- **IVF** (what this project uses today) — books get sorted into labeled bins first,
  roughly by topic; a search only checks the handful of bins closest to your question,
  not the whole shelf. Faster than Flat, at some risk of missing a book that landed in an
  unexpected bin.
- **HNSW** — instead of bins, books are linked into a "friend network," where similar
  books are connected to each other. A search starts somewhere and hops from friend to
  friend, getting closer each hop. A different speed/accuracy/memory trade-off than IVF —
  often faster to search, but the friend-network itself costs more memory to store.
- **IVF-PQ** — same bins as IVF, but each book's "vector fingerprint" gets *compressed*
  first (a low-resolution thumbnail instead of the full photo), so many more books fit in
  memory at once. Cheaper on memory, costs some accuracy.

```mermaid
flowchart LR
  subgraph flat["Flat — check every book"]
    direction LR
    F1(("📖")) --- F2(("📖")) --- F3(("📖")) --- F4(("📖"))
  end
```

```mermaid
flowchart LR
  subgraph ivf["IVF — sorted bins (used today)"]
    direction TB
    binA["Bin A: 📖📖📖"]
    binB["Bin B: 📖📖📖"]
  end
  subgraph hnsw["HNSW — friend network"]
    direction TB
    n1((📖)) --- n2((📖))
    n2 --- n3((📖))
    n1 --- n3
  end
```

### What "implementing the comparison" actually means

The good news: nothing new needs to be *invented*. `scripts/build_index.py` already has an
`--index-kind` flag that accepts all four strategies (`flat`, `ivf_flat`, `hnsw_flat`,
`ivf_pq`) — the code that builds any of them already exists, and Flat is already built on
every single benchmark run (as the gold answer key). What's missing is simply *running the
same benchmark once per strategy and putting the results side by side*:

1. **Build one set of indexes per strategy** — same corpus, same shard count, one command
   per strategy:
   ```bash
   python scripts/build_index.py --input-jsonl data/scifact.jsonl \
     --out indexes/scifact_ivf/s4  --shards 4 --index-kind ivf_flat
   python scripts/build_index.py --input-jsonl data/scifact.jsonl \
     --out indexes/scifact_hnsw/s4 --shards 4 --index-kind hnsw_flat
   python scripts/build_index.py --input-jsonl data/scifact.jsonl \
     --out indexes/scifact_pq/s4   --shards 4 --index-kind ivf_pq
   ```
2. **Run the exact same benchmark against each one**, so it's a fair comparison:
   ```bash
   python scripts/run_bench.py --index-base indexes --dataset scifact_ivf  --shards-list 4 --out results/ivf.jsonl
   python scripts/run_bench.py --index-base indexes --dataset scifact_hnsw --shards-list 4 --out results/hnsw.jsonl
   python scripts/run_bench.py --index-base indexes --dataset scifact_pq   --shards-list 4 --out results/pq.jsonl
   ```
3. **Put recall@10, p99, QPS, and memory footprint side by side.** The project's dashboard
   already computes real on-disk index size per build (Section 10) — extending that to
   show one row per *strategy* instead of one row per *shard count* is the same code,
   pointed at three builds instead of one.

One catch worth knowing before trusting the numbers: it wouldn't be a fair fight to compare
each strategy's *default* settings, because each has its own knob trading accuracy for
speed — IVF has `nprobe` (how many bins to check per search), and PQ has how hard each
fingerprint gets compressed. A fair comparison means sweeping each strategy's own knob and
plotting a recall-vs-speed *curve* per strategy, not a single point each — otherwise the
"winner" might just be whichever one happened to get tuned more generously. HNSW is a good
example of why this is worth doing carefully: this project currently only exposes its
*build-time* knob (`hnsw_m`, how densely the friend-network gets connected when it's
built), not FAISS's `efSearch` (how many friend-hops to try *per search*, adjustable
without rebuilding) — so a real comparison would need that added to `IndexConfig` first,
not just plugged in with FAISS's default.

The most natural way to build this without duplicating existing work: a new script (e.g.
`scripts/compare_index_kinds.py`) that loops over `["flat", "ivf_flat", "hnsw_flat",
"ivf_pq"]`, runs the two commands above for each, and writes one combined table — the same
pattern `scripts/build_indexes_sweep.py` already uses to sweep *shard count*, reused to
sweep *index kind* instead.

---

*For the technical version of everything above: [`README.md`](../README.md) (how to run it),
[`paper/proposal.tex`](../paper/proposal.tex) (the original plan), and
[`docs/implementation.md`](implementation.md) (how each module works, and what is not measured).*
