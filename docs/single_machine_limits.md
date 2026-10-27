# Limits of a single machine

Every performance result in the report was measured on one laptop. This document
lists, with measurements, the resources that the MPI ranks and threads share there,
what each one prevents, and what was and was not achievable. The report's section
"Limits of a Single Machine" is the condensed version.

**Machine.** Apple M4: 10 CPU cores (4 performance "P" + 6 efficiency "E"), an
integrated GPU, 16 GB unified memory (nominally 120 GB/s), macOS (Darwin 25.6.0),
Open MPI 5.0.9, FAISS-CPU 1.13.2 (built against Apple Accelerate), PyTorch 2.11.0.
An interactive desktop (including the IDE) ran during all measurements.

## Summary

| # | Shared resource | Measured | What it prevents |
|---|---|---|---|
| L1 | One memory system | 64 GB/s from 1 process, 73 GB/s from 2-4, 111 GB/s peak | Scaling of bandwidth-bound kernels (IVF-Flat, Flat) beyond ~2.4x; any benefit of MPI over OpenMP |
| L2 | Heterogeneous, unpinnable cores | Every speedup curve changes slope at p = 5 | Efficiency near 1 beyond 4 workers; reproducible single runs |
| L3 | One GPU for the dominant stage | Encoder 4-6 ms/query on the GPU, 89% of query time | End-to-end speedup above ~1.1x |
| L4 | Two OpenMP runtimes (torch + FAISS) | Livelock / SIGSEGV with > 1 thread | Multi-threaded FAISS in any process that also encodes |
| L5 | Busy-polling MPI ranks | Pipelined MPI run 0.97x of sequential | Overlap gains when idle ranks share cores with the coordinator |
| L6 | 16 GB memory | Full trec-covid build swapped heavily (failures.md F5) | Corpora beyond 171,332 documents |
| L7 | No network; noisy desktop | Loopback / shared memory only | Any measurement of network communication cost |

## L1 — One memory system for all cores

`scripts/probe_bandwidth.py`: each of r processes streams its own 192 MiB array with
FAISS's inner-product kernel (`results/raw/bandwidth_probe.jsonl`).

| processes | 1 | 2 | 3 | 4 | 5 | 6 | 8 | 10 |
|---|---|---|---|---|---|---|---|---|
| aggregate GB/s | 64 | 73 | 73 | 73 | 97 | 109 | 111 | 90 |

One P-core already draws almost all of the bandwidth the four P-cores can reach
together; more bandwidth appears only when processes run on E-cores.

Consequence for the strong-scaling kernel (`results/raw/scaling_*.jsonl`):

- IVF-Flat's scan streams 48 GB/s on one thread, 65 GB/s on 4, 92 GB/s on 10, so its
  speedup flattens at 2.40x (OpenMP) and 1.52x (pure MPI).
- Exact Flat under pure MPI gains nothing for r = 2-4 (1.06-1.07x): its ranks stream
  disjoint partitions at 73.5 GB/s together, exactly the probe's ceiling. The measured
  MPI curve tracks the probe's bandwidth ratio.
- IVF-SQ8 (8-bit codes, 4x fewer bytes, decode work per byte) streams under 2 GB/s per
  thread and keeps scaling: 5.28x OpenMP, 5.15x hybrid, 3.64x MPI at p = 10.

On a cluster each node brings its own memory system; that is the condition under which
pure MPI can overtake OpenMP for a bandwidth-bound kernel, and it cannot be produced on
one machine.

## L2 — Heterogeneous, unpinnable cores

macOS supports no thread or process binding (`mpirun --bind-to none` is used), so the
scheduler decides which threads run on P- and E-cores. Work is divided statically
(equal shards, equal blocks of queries), so a worker on an E-core slows every batch:

- IVF-SQ8 speedup: 3.44x at p = 4, 3.35x at p = 5 (OpenMP); 3.38x then 2.92x (MPI).
- Pure MPI: time inside the collectives (mostly waiting for the slowest rank) jumps
  from 0.016 s per pass at r = 4 to 0.11-0.13 s at r >= 5, 26-31% of the pass.
- Repeated shard sweep (`results/raw/shard_sweep_repeated.jsonl`): one of three
  trec-covid S = 1 runs had 2.2x lower throughput than the other two (search 0.27 vs
  0.115 ms/query). A single run in that state is what produced the earlier, now
  withdrawn, "35% gain at S = 2" result.

## L3 — One shared accelerator for the dominant stage

`sentence-transformers` puts the encoder on the Apple GPU (MPS) when one exists.

- Encoding takes 5.6 of 6.3 ms per scifact query (89%) in the sequential pipeline run
  (`results/raw/pipeline_speedup.jsonl`).
- On the GPU the per-query time did not improve with batch sizes 16-128 (probe:
  4.06 / 4.03 / 4.15 / 4.34 ms per trec-covid query).
- On the CPU it is slower and scales poorly: 8.4 ms/query on 1 thread, 4.6 ms on 10
  (1.8x) (probe).
- FAISS's BLAS path (batches >= 20 queries) runs on Accelerate's AMX unit, also shared
  and outside OpenMP's control; the scaling kernel disables it
  (`faiss.cvar.distance_compute_blas_threshold`).

With one GPU there is no second encoder to run in parallel, so the pipeline is bounded
at sum(stages)/max(stage) = 1.12x and Amdahl's law bounds any CPU parallelisation at
1/(0.89 + 0.11/s) <= 1.12x. Measured: 1.06x standalone.

## L4 — Two OpenMP runtimes in one process

torch and the faiss-cpu wheel each ship `libomp`. A process that loads both livelocks
or crashes with more than one OpenMP thread (`docs/failures.md`, F2 and F4), so the
standalone driver and the MPI coordinator run with `OMP_NUM_THREADS=1`. Multi-threaded
FAISS is therefore only possible in processes that never load torch: the shard ranks
and the strong-scaling kernel.

## L5 — Busy-polling MPI ranks

Open MPI's shared-memory transport waits by polling. In the serving pipeline the four
shard ranks poll while waiting for the next broadcast, occupying four cores and
competing with the coordinator's threads: encoding is 22% and reranking 27% slower in
the pipelined MPI run than in the sequential one, and the pipelined run is slower
overall (0.97x).

## L6 — Memory capacity

16 GB holds the 171,332-document corpus, its vectors and indexes, but the offline build
materialises the whole corpus in memory and swapped heavily at that size
(`docs/failures.md`, F5). The coordinator's BM25 index grows with N, not N/S. Larger
corpora were not attempted.

## L7 — No network, and a busy desktop

Ranks communicate through shared memory or loopback TCP (container-per-rank), so
network latency and bandwidth are never exercised. The interactive desktop adds noise,
mostly at p = 10 where no core is idle: the bandwidth probe drops from 111 GB/s at 8
processes to 90 GB/s at 10, and the p = 10 error bars in the speedup figure are the
widest.

## What was tested here

- Correctness of the parallel search at every p: the two-phase kernel returns the same
  score lists as the sequential IVF search for all 3,840 queries (IVF-Flat, IVF-SQ8).
- Strong scaling of the retrieval kernel, 1-10 processing elements, pure OpenMP, pure
  MPI and hybrid MPI+OpenMP, for three index types, 5 timed passes each.
- Pipeline speedup against a sequential run of the same stages, standalone and MPI.
- The machine's aggregate memory bandwidth versus process count.
- A repeated two-corpus shard sweep.

## What is not achievable on one machine

1. **Multi-node scaling**, where each MPI rank gets its own memory bandwidth and
   capacity, and where pure MPI is expected to scale past OpenMP for bandwidth-bound
   kernels.
2. **Network communication costs** (latency, bandwidth, the RTT term of the scaling
   model) on a real interconnect.
3. **An end-to-end speedup well above 1.1x**, which needs several encoders running in
   parallel (several GPUs or nodes).

All three need a multi-node cluster partition, ideally with a GPU per node. The drivers
already run unchanged under `mpirun` across hosts.

## Reproducing

```bash
# Strong scaling (writes results/raw/scaling_<kind>.jsonl; ~1-5 min per kind)
bash scripts/run_scaling_sweep.sh ivf_flat 3840
bash scripts/run_scaling_sweep.sh ivf_sq8 3840
bash scripts/run_scaling_sweep.sh flat 480

# Memory bandwidth vs processes
for r in 1 2 3 4 5 6 8 10; do
  KMP_DUPLICATE_LIB_OK=TRUE mpirun --bind-to none -np $r \
    .venv/bin/python scripts/probe_bandwidth.py results/raw/bandwidth_probe.jsonl
done

# Pipeline speedup (sequential vs pipelined, standalone and MPI)
bash scripts/run_pipeline_speedup.sh indexes/scifact/s4 4 400 3

# Repeated shard sweep, both corpora
bash scripts/run_shard_sweep_repeated.sh 3

make figures   # regenerates every figure and table from results/raw/
```

The strong-scaling sweep needs `indexes/trec_covid/s1` (vectors and ids); it trains its
own quantizers and caches per-rank shards under `indexes/trec_covid_scaling/` (about
4.6 GB, regenerable).

## Container-per-rank simulation (Docker)

`bash scripts/run_scaling_docker.sh` runs the two-phase kernel (IVF-Flat, 1,920 queries)
with one MPI rank per container over TCP, and the same rank counts inside one container
(shared memory), in 4 capped containers built from the slim `docker/Dockerfile.scaling`
image. Results: `results/raw/docker/scaling_docker_ivf_flat.jsonl`, report Table
`tab:docker`.

Median over three launches per configuration (alternating which topology runs first),
each launch the median of five timed passes:

| r × t | per-rank containers (TCP) | one container (shared memory) |
|---|---|---|
| 2×1 | 1.49×, comm. 3% | 1.52×, comm. 3% |
| 4×1 | 1.78×, comm. 11% | 2.02×, comm. 5% |
| 2×2 | 1.92×, comm. 12% | 2.08×, comm. 8% |

TCP messaging between isolated ranks doubles the communication share at four ranks and
costs about 12% of the speedup.
All containers share one host, so this does not show the per-node memory bandwidth of a
real cluster. The script stops before a configuration if host free memory falls below 20%
or swap exceeds 1.7 GB; on a loaded laptop it stopped before measuring, and the reported
runs were taken after a restart.
