# Project Demo

## 0. Setup (once per terminal)

```bash
cd Sharded-FAISS-Retrieval-for-Scalable-Retrieval-Augmented-Generation
source .venv/bin/activate
export KMP_DUPLICATE_LIB_OK=TRUE HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
```

- `KMP_DUPLICATE_LIB_OK=TRUE`: PyTorch and faiss-cpu each ship an OpenMP runtime on macOS; a process that
  loads both aborts with "OMP: Error #15" without it.
- `HF_HUB_OFFLINE=1`: the encoder model is loaded from the local cache, so nothing downloads during the talk.

## 1. One command that shows everything (13 s)

```bash
make demo
```

```
== 1/3  Correctness: sharded top-k equals unsharded top-k (offline, seeded vectors)
47 passed in 0.07s
== 2/3  Serving path: 4 shard ranks + coordinator, pipelined (encode | search | merge | rerank)
mpi (pipelined) results: q=200 shards=4 encoder=mps:0 mean_recall@10=0.9975 ... p99_ms=14.64 QPS=129.5
== 3/3  Strong scaling, IVF-Flat on trec-covid (N=171,332): same work, p=4 three ways
[ivf_flat] sequential r=1 t=1 p= 1  T=0.176s ...  recall@10=0.9534
[ivf_flat] openmp     r=1 t=4 p= 4  T=0.104s ...  recall@10=0.9534
[ivf_flat] mpi        r=4 t=1 p= 4  T=0.119s ...  recall@10=0.9514
[ivf_flat] hybrid     r=2 t=2 p= 4  T=0.111s ...  recall@10=0.9514
  1 rank(s) x 4 thread(s): speedup 1.69x
  4 rank(s) x 1 thread(s): speedup 1.48x
  2 rank(s) x 2 thread(s): speedup 1.59x
```

## 2. Hardware

```bash
sysctl -n machdep.cpu.brand_string                                   # Apple M4
sysctl hw.ncpu hw.perflevel0.physicalcpu hw.perflevel1.physicalcpu   # 10 = 4 performance + 6 efficiency
sysctl hw.memsize                                                    # 17179869184 B = 16 GB unified memory
sysctl hw.perflevel0.l2cachesize hw.perflevel1.l2cachesize           # L2: 16 MB (P cluster), 4 MB (E cluster)
system_profiler SPDisplaysDataType | grep -E "Chipset|Cores"         # GPU: 8 cores
python -c "import torch; print(torch.backends.mps.is_available())"   # True: the encoder runs on the GPU
```

## 3. Software stack

```bash
mpirun --version                                                     # Open MPI 5.0.9
python -c "from mpi4py import MPI; print(MPI.Get_library_version()); print(MPI.Get_version())"   # MPI 3.1
python -c "import faiss; print(faiss.__version__, faiss.omp_get_max_threads())"                  # 1.13.2 10
ompi_info | grep -i "thread support"                                 # MPI_THREAD_MULTIPLE: yes
python -c "from mpi4py import MPI; print(MPI.Query_thread() == MPI.THREAD_MULTIPLE)"             # True
```

mpi4py initialises MPI with `MPI_THREAD_MULTIPLE`. In the serving pipeline only the main thread makes
MPI calls; the encode and merge threads talk to it through bounded queues.

## 4. MPI: ranks, processes, mapping

```bash
# One process per rank: rank id, world size, host, PID
mpirun -np 4 python -c "from mpi4py import MPI; import os; c = MPI.COMM_WORLD; \
print(f'rank {c.Get_rank()} of {c.Get_size()} on {MPI.Get_processor_name()} pid {os.getpid()}')"

# More ranks than cores (10) is refused unless you allow it
mpirun -np 12 python -c "pass"                       # "There are not enough slots available"
mpirun --oversubscribe -np 12 python -c "pass"       # runs

# How ranks are placed: mapping policy BYCORE, 10 slots on this node
mpirun --display map -np 2 python -c "pass"

# Binding: macOS cannot bind processes to cores, so the scripts use --bind-to none
mpirun --bind-to core -np 2 python -c "pass"         # "at least one node does NOT support binding"
# On Linux:  mpirun --bind-to core --display bindings -np 4 ...
```

What each rank does in this project:

| Program | Ranks | Roles |
| --- | --- | --- |
| `run_bench_mpi.py` (serving) | S + 1 (+ E) | rank 0 encodes, broadcasts, merges, reranks; ranks 1..S each search one shard; ranks S+1..S+E are optional CPU encoders |
| `run_scaling.py` (kernel) | r | SPMD: every rank owns a shard; rank 0 also broadcasts and merges (Bcast, Allgather, Gather) |

## 5. OpenMP: threads inside a rank

```bash
OMP_NUM_THREADS=4 python -c "import faiss; print(faiss.omp_get_max_threads())"   # 4
```

- `run_scaling.py --threads t` and `run_bench_mpi.py --omp-threads t` set the FAISS threads per rank.
- FAISS splits the queries of one batch across those threads.
- Processing elements p = r × t (ranks × threads per rank), at most 10 on this machine.

## 6. Running the project

Serving pipeline, 4 shards (5 ranks):

```bash
OMP_NUM_THREADS=1 mpirun --bind-to none -np 5 python scripts/run_bench_mpi.py \
  --index-root indexes/scifact/s4 --shards 4 --queries 200 --schedule pipelined
```

| Add or change | What it shows |
| --- | --- |
| `--schedule sequential` | The baseline for the pipeline speedup (same stages, one batch at a time) |
| `--timeout-s 0.05` | Straggler path: merge whatever arrives within 50 ms (no exact top-k guarantee if a shard is late) |
| `--no-rerank` | Turns BM25 reranking off (on by default) |
| `-np 7 --encoder-ranks 2 --gpu-share 0.6 --encode-queue-depth 32` with `OMPI_MCA_mpi_yield_when_idle=1` in front | Encoder replicas: GPU + 2 CPU ranks, the 1.39× configuration |

## 7. Scaling: strong, hybrid, weak

One configuration of the strong-scaling kernel (IVF-Flat, trec-covid, same total work at every p):

```bash
OMP_NUM_THREADS=1 mpirun --bind-to none -np 1 python scripts/run_scaling.py --kind ivf_flat --threads 1 --queries 1920 --reps 3 --out /dev/null   # p = 1
OMP_NUM_THREADS=4 mpirun --bind-to none -np 1 python scripts/run_scaling.py --kind ivf_flat --threads 4 --queries 1920 --reps 3 --out /dev/null   # pure OpenMP
OMP_NUM_THREADS=1 mpirun --bind-to none -np 4 python scripts/run_scaling.py --kind ivf_flat --threads 1 --queries 1920 --reps 3 --out /dev/null   # pure MPI
OMP_NUM_THREADS=2 mpirun --bind-to none -np 2 python scripts/run_scaling.py --kind ivf_flat --threads 2 --queries 1920 --reps 3 --out /dev/null   # hybrid
```

- `--kind ivf_sq8` for 8-bit codes, `--kind flat` for exact search (use `--queries 480`).
- The full sweeps take minutes; don't run them live: `make scaling` (strong) and
  `bash scripts/run_weak_scaling.sh ivf_sq8 480 /dev/null` (weak, 480 queries per PE).
- Careful: `make scaling`, and the weak-scaling script without its third argument, overwrite the
  committed results in `results/raw/`. The `/dev/null` above keeps them safe.

Formulas:

| Quantity | Formula |
| --- | --- |
| Speedup | S(p) = T(1) / T(p), baseline = 1 rank × 1 thread |
| Efficiency | E(p) = S(p) / p |
| Karp–Flatt serial fraction | e = (1/S − 1/p) / (1 − 1/p) |
| Amdahl (stage with share f sped up s times) | S ≤ 1 / ((1 − f) + f / s); pipeline bound = Σ stage / max stage = 6.29 / 5.59 = 1.12 |
| Weak-scaling efficiency (work grows with p) | E_w(p) = T(1) / T(p) |
| Roofline | attainable FLOP/s = min(peak FLOP/s, arithmetic intensity × bandwidth) |

## 8. Hardware limits: bandwidth and compute

```bash
for r in 1 2 4; do mpirun --bind-to none -np $r python scripts/probe_bandwidth.py; done
# {"ranks": 2, "aggregate_gb_s": 72.9, "per_rank_gb_s": 36.5}   (1 rank: ~64 GB/s, 2–4 ranks: ~73 GB/s)

python scripts/probe_compute.py                     # 9 s
# float32: 38 GFLOP/s on 1 thread, 163 on 10;  sq8: 4.8 and 24.5;  0.052 vs 0.416 ns per element (8×)
```

Each process streams its own 192 MiB array through FAISS's inner-product kernel; the aggregate is the
bytes read per second summed over processes. Arithmetic intensity: float32 0.5 flop/byte, SQ8 2 flop/byte.

## 9. Correctness

```bash
python -m pytest -q tests/test_sharded_equivalence.py tests/test_merge_topk.py tests/test_partition.py   # 47 passed
make smoke                                          # full offline check, under a minute
python -c "import numpy as np; [print(s, len(np.load(f'indexes/scifact/s4/shard_{s:04d}/ids.npy'))) for s in range(4)]"
# 1296 1296 1296 1295: shard j mod S keeps shards within one document of each other
```

The `recall@10` printed by `run_scaling.py` is the same at every p for the same index: the two-phase
kernel returns the single-process IVF scores (ids differ only among tied duplicate abstracts).

## 10. Watching a run (second terminal)

Start a longer run in terminal 1:

```bash
OMP_NUM_THREADS=4 mpirun --bind-to none -np 2 python scripts/run_scaling.py \
  --kind ivf_flat --threads 4 --queries 3840 --reps 60 --out /dev/null
```

Then in terminal 2:

```bash
pgrep -fl run_scaling                              # the launcher (prterun) and one python per rank
launcher=$(pgrep -x prterun | head -1)
pgrep -P $launcher                                 # the rank PIDs (children of the launcher)
ps -o pid,ppid,%cpu,rss,command -p $(pgrep -d, -P $launcher)   # ~300% CPU per rank: its threads are busy
ps -M -p <rank pid> | tail -n +2 | wc -l           # threads in one rank: 5 with --threads 4 (OpenMP team + a helper)
top -o cpu                                         # live view, q to quit
```

- Activity Monitor → Window → CPU History shows one graph per core, so you can see the cores fill up.
- `sudo powermetrics --samplers cpu_power -i 1000 -n 1` reports activity per cluster (P vs E); it asks
  for your password.

## 11. Containers and multi-node

```bash
make docker-sim          # one Linux container with Open MPI
make docker-multinode    # one rank per container over TCP (still one host)
```

Across real machines (not yet measured; routes in [docker/README.multinode.md](../docker/README.multinode.md#running-on-several-hosts)):

```bash
mpirun --hostfile hosts.cloud --map-by node --bind-to none -np 3 hostname
```

## 12. Likely questions

| Question | Short answer | Show with |
| --- | --- | --- |
| How many processes and threads? | Serving: S + 1 ranks (+ E encoder ranks). Kernel: r ranks × t threads = p | §4, §10 |
| What does each rank do? | Rank 0 coordinates; ranks 1..S search one shard each | §4 table |
| Where is the communication? | Per 120-query batch: Bcast 184 KB, Allgather 23 KB per rank, Gather 14 KB per rank | `run_scaling.py` |
| Why does MPI scale worse than OpenMP here? | All ranks share one memory system; extra processes add messages, not bandwidth | §8 bandwidth probe |
| Why no thread pinning? | macOS does not support binding (`--bind-to core` fails); on Linux use `--bind-to core` | §4 |
| What is the baseline for speedup? | The same code with 1 rank × 1 thread | §7, first command |
| Is the parallel result correct? | Same scores as single-process IVF at every p; sharded top-k = unsharded top-k for exact indexes | §9 |
| Strong vs weak scaling? | Strong: fixed total work. Weak: 480 queries per PE, work grows with p | §7 |
| Why is the pipeline only 1.06×? | Encoding is 89% of query time, so the bound is 1.12× (Amdahl) | `--schedule sequential` vs `pipelined` |
| What MPI thread level? | `MPI_THREAD_MULTIPLE` provided; only the main thread calls MPI | §3 |
| More ranks than cores? | Refused unless `--oversubscribe` | §4 |
| How do you avoid deadlock on the straggler path? | Point-to-point on both sides with matched probes (`improbe`); a `gather()` that rank 0 never calls would be an erroneous program | §6 `--timeout-s` |
| Is the load balanced? | Hash partitioning `id mod S`: shard sizes differ by at most one document | §9 |
