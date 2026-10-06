# Operational failure log — corpus scaling

Failures encountered while scaling the evaluation corpus from BEIR `scifact`
(N = 5,183) toward `trec-covid` (N = 171,332), on the machine described in the
report's experimental setup (Apple M4, 10 cores, 16 GB unified memory, macOS).

Each entry gives the symptom as observed, the diagnosis, and the resolution.
Several of these are environment-specific and will not reproduce on a machine
with more memory or a Linux host; they are recorded because they cost real time
and because two of them were misdiagnosed before being understood.

---

## F1 — Container embedding is 12× slower than native

**Symptom.** Building shard indexes inside the coordinator container ran for 71
minutes without producing shard output. `docker stats` showed the container
pinned at ~199% CPU and 1.5 GiB, so it was working, not hung.

**Diagnosis.** `docker/compose.multinode.yml` sets `OMP_NUM_THREADS=2`, which is
correct for the *query* benchmark — it controls per-shard FAISS threading and
pinning it keeps shard-count comparisons fair — but wrong for a one-off bulk
embed, which is the dominant cost of an index build. Measured in-container rate
at 2 threads: **14.3 docs/s**, projecting to **200 minutes** for 171,332
documents. Native rate on the same machine: **187 docs/s**.

**Resolution.** Build indexes natively and mount or copy the result into the
container volume, rather than embedding inside a thread-limited container. The
build is an offline, one-time step; only the query path needs to run in the
container topology.

**Open item.** A single `OMP_NUM_THREADS` value serves both the build and the
query path. These have opposite requirements and should be configured
separately.

---

## F2 — `OMP_NUM_THREADS=8` deadlocks the native build

**Symptom.** A native build launched with `OMP_NUM_THREADS=8` accumulated **70
seconds of CPU time in 71 minutes of wall clock** (~1.6% of one core). Memory
was stable, no error was raised, and the process never progressed.

**Diagnosis.** `torch` and the `faiss-cpu` wheel each bundle their own OpenMP
runtime on macOS. The project README documents this as a segfault/`OMP: Error
#15` hazard; with `KMP_DUPLICATE_LIB_OK=TRUE` set but a thread count above 1,
the two runtimes contend rather than crash outright, and the process livelocks.

**Resolution.** Follow the README's documented workaround in full:
`OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE`. Setting only the second is not
sufficient.

**Note.** Single-threaded is not a penalty here. Measured throughput at
`OMP_NUM_THREADS=1` is **212 docs/s**, *higher* than the 187 docs/s obtained
with threads unset, because the contention disappears.

---

## F3 — Build blocked on Hugging Face hub network I/O

**Symptom.** A native build with thread settings corrected still ran at roughly
8% CPU. The log contained `Warning: You are sending unauthenticated requests to
the HF Hub`.

**Diagnosis.** Without `HF_HUB_OFFLINE=1`, `sentence-transformers` revalidates
the cached model against the hub. Unauthenticated requests are rate-limited, and
the process blocks on network I/O rather than computing.

**Resolution.** `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1` once the model is
cached.

**Cross-reference.** This is the same contamination documented in the report's
profiling section, where a naive profile attributed roughly 55% of samples to
`_ssl._SSLSocket.read`. The profiling driver already pins offline mode for this
reason; the index build did not.

---

## F4 — Segmentation fault at 100,000 documents

**Symptom.** `build_index.py` exited with code **139** (SIGSEGV) partway through
a 100,000-document build, leaving a leaked `loky` semaphore.

**Diagnosis.** The dual-OpenMP conflict of F2, manifesting as the crash the
README describes rather than as a livelock. The run had
`KMP_DUPLICATE_LIB_OK=TRUE` but not `OMP_NUM_THREADS=1`.

**Resolution.** As F2 — both variables are required.

---

## F5 — Host memory exhaustion, and the underlying design limit

**Symptom.** With the correct thread and offline settings, the full 171,332-doc
build still ran at ~9% CPU. `sysctl vm.swapusage` reported **7.9 GB of 9.2 GB
swap in use** with 159,216 pageouts.

**Diagnosis.** Two compounding causes.

1. The Docker VM held 7.7 GiB of the machine's 16 GB while the native build ran.
   Stopping the containers recovered free memory to 6.4 GiB, but already-swapped
   pages do not drain on their own.
2. More fundamentally, `build_index.py` loads the **entire corpus into memory at
   once**: `read_jsonl` materialises all documents as Python objects, then the
   full text list is passed to `encode_texts` in a single call. At 171k
   documents this is several GiB of Python objects before any embedding starts.

The second cause is a property of the implementation, not of the machine. It
sets a corpus ceiling proportional to available RAM rather than to index size.

**Resolution.** The full 171,332-document build did complete once F2, F3 and F4
were all corrected simultaneously and the Docker topology was stopped, producing
four shards of 42,833 documents each. It ran well below the 212 docs/s measured
on a 600-document probe, because that probe never allocated enough to swap; the
projection was therefore optimistic, but the build was viable.

The memory behaviour remains a design limit rather than a solved problem:

- Streaming the build --- read, embed and write in chunks, so peak memory is
  bounded by chunk size rather than corpus size --- is the correct fix and is not
  implemented. Without it the reachable corpus size is bounded by RAM.
- Corpora beyond 171,332 documents were not attempted on this machine.

**Follow-on.** Shard counts $S = 1$ and $S = 2$ were then produced without
re-embedding, by reloading the stored per-shard `vectors.npy`/`ids.npy` payloads,
re-partitioning and rebuilding only the FAISS indexes. This took 4 and 3 seconds
respectively against roughly 40 minutes of re-embedding, and is the approach to
prefer whenever only the shard count changes.

**Note.** This is a second instance of the architectural pattern the report
already documents for BM25 — a component whose memory scales with *N* rather
than with *N/S*, so sharding does not relieve it. Here it affects the offline
build; for BM25 it affects the online coordinator.

---

## F6 — Stale artifacts misread as fresh output

**Symptom.** Shard directories appeared under `indexes/trec_covid/s4` while a
build was still running, suggesting completion.

**Diagnosis.** The files were left over from an earlier 50,000-document build:
timestamps were from a previous date and `ids.npy` contained 12,516 entries
(≈ 50,000/4), not the expected ≈ 42,833.

**Resolution.** Verify shard contents rather than directory existence. Checking
`len(np.load(shard/'ids.npy'))` against the expected `N/S` distinguishes a
completed build from a stale one.

---

## F7 — `docker compose down -v` destroyed the topology and its data

**Symptom.** Containers reported as running were absent on inspection.

**Diagnosis.** A teardown was executed at the end of a prior working session.
The `-v` flag removes named volumes as well as containers, discarding the
ingested corpus and built indexes along with them.

**Resolution.** `docker compose stop` to pause a topology; reserve `down -v` for
deliberate disposal. `scripts/run_multinode.sh` prints the teardown command but
does not execute it.

---

## Configuration that works

For index builds on this machine:

```bash
OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE \
TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
python scripts/build_index.py --input-jsonl <corpus> --out <dir> \
    --shards 4 --index-kind ivf_flat --omp-threads 1 --batch-size 128
```

with the Docker topology stopped (`docker compose -f docker/compose.multinode.yml
stop`) to keep the build out of swap.

Measured throughput in this configuration: **212 docs/s**, bounded in practice
by available memory rather than by CPU (F5).
