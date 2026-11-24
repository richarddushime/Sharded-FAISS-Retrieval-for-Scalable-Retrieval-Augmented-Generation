# Multi-node scaling: three cloud VMs with a Mac coordinator

**Status: plan. Nothing in this document has been measured yet.**

Every result in the report comes from one laptop ([single_machine_limits.md](single_machine_limits.md)).
`docker/compose.multinode.yml` changes the MPI transport but not the host. This document describes
how to run the existing kernels on four real machines:

| Node | Role |
|---|---|
| `vm1`, `vm2`, `vm3` (cloud) | Workers. They hold the shards and run the search. |
| Mac, Apple M4 (edge) | Coordinator. It encodes queries on its GPU, then merges and reranks the results. It does not search in the main experiments. |

No new code is required. `scripts/run_scaling.py` and `scripts/run_bench_mpi.py` are plain MPI
programs, so a hostfile and identical environments on every node are enough.

## Why it matters for this project

| Single-machine limit | What the VMs add | Experiment |
|---|---|---|
| L1: one memory system (73 GB/s for 2–4 processes; pure-MPI exact Flat 1.06×) | Each VM has its own memory bus. This tests the report's prediction that pure MPI overtakes OpenMP for bandwidth-bound IVF-Flat/Flat. | M1 |
| L6: 16 GB of RAM caps the corpus at 171,332 documents | Each VM holds 1/r of the index, so the corpus can grow with the node count. | M1 (weak) |
| L3: on one machine, the GPU encoder (89% of query time) shares cores and memory with the search | Search moves to the VMs, leaving the Mac to encode, merge and rerank. | M2 |
| L7: no network, only loopback or shared memory | Real latency makes β in QPS ≈ S / (α log S + β·RTT + γ) identifiable (E04). | M2, M3 |

This is the usual edge–cloud split for RAG: the encoder runs near the user and the index runs in
the cloud. Shards return only top-k (score, id) pairs, 12 bytes per candidate, so the traffic per
query is small.

## What crosses the network

Payload per micro-batch of 120 queries in the two-phase kernel (`run_scaling.py`; d = 384,
nprobe = 16, k = 10):

| Collective | Payload |
|---|---|
| `Bcast` of the query vectors | 120 × 384 × 4 B ≈ 184 KB from rank 0 |
| `Allgather` of candidate cells (2 calls) | 120 × 16 × 12 B ≈ 23 KB per rank |
| `Gather` of the shard top-k (2 calls) | 120 × 10 × 12 B ≈ 14 KB per rank |

The volume is small, so the cost is set by latency, not bandwidth. A 3840-query pass makes
32 batches × 5 collectives = 160 latency-bound steps, so the overhead is roughly 160 × RTT. That
is about 0.16 s at 1 ms (VMs in one region) and about 5 s at 30 ms (Mac to cloud). For comparison,
a sequential pass takes 0.34 s for IVF-Flat and 1.51 s for IVF-SQ8 on the M4. **This is why M1
keeps the Mac out of the kernel. Where a WAN link is involved, raise `--batch` (for example to 960)
to amortise the round trips.** Report the batch size with every result.

## One-time setup

1. **Network.** All ranks of one job must reach each other on arbitrary TCP ports, because Open MPI
   opens connections in both directions.
   - M1 runs only on the VMs. If they share a private subnet, use that subnet and launch from `vm1`.
   - M2 includes the Mac, which sits behind NAT. Put the Mac and the three VMs on one WireGuard or
     Tailscale overlay, and keep MPI off the public internet. The tunnel's encryption is part of the
     measured cost, so compare only runs that used the same network path.
2. **Identical software.** Use the same Open MPI release on every node (the Mac has 5.0.9), with
   mpi4py built against it, and the same minor versions of Python, NumPy and FAISS. On Linux,
   conda-forge is the simplest way to match them. Open MPI requires matching versions, and FAISS
   versions change both timing and tie-breaking. The VMs never load the encoder model, because it
   loads lazily on the first encode and only the coordinator encodes.
3. **Identical paths.** `mpirun` starts the same command line on every host. Put the checkout and
   its virtualenv at one common path on every node, for example by symlinking `/opt/sfr` to the
   repository, and launch with `--wdir /opt/sfr`.
4. **SSH.** Set up passwordless SSH from the launching node to every node with per-user keys (Mac to
   VMs for M2, `vm1` to `vm2` and `vm3` for M1). Do not reuse the key baked into
   `Dockerfile.multinode`, which exists only for the local compose network.
5. **Data.** There is no shared filesystem, so copy the inputs with `rsync` in advance:
   - **M1, to every VM:** `indexes/trec_covid/s1/shard_0000/{vectors,ids}.npy` (~263 MB), plus
     `indexes/trec_covid_scaling/<kind>_nlist1655_trained.index` and `gt_q*_k10.npy`. Every rank
     memory-maps the vectors to select its own documents. Rank 0 writes the trained quantizer and the
     other ranks read it after a barrier, so without a pre-copied file they fail. Each VM builds its
     per-rank shard cache (`r<R>/shard_<i>`) locally on the first run, outside the timed region.
   - **M2:** build a three-shard index on the Mac, one shard per VM:
     `python scripts/build_index.py --input-jsonl data/scifact.jsonl --out indexes/scifact/s3 --shards 3 --index-kind ivf_flat`.
     The Mac keeps all of `indexes/scifact/s3/`, because the coordinator loads every shard for its
     exact reference and the BM25 reranker. Shard rank i (i = 1, 2, 3) reads only
     `shard_000<i-1>`, so the VMs need only that directory. Copying the whole of `s3` (a few tens of
     MB) to every VM is simpler.
6. **Mac hygiene.** Run `caffeinate -i`, allow incoming connections for `prted` and `python` in the
   macOS firewall, and keep the Mac plugged in. The M4 is fanless and its encoder throttles under
   sustained load, so keep the 20 s cool-downs and ABBA ordering used in the other sweeps.
7. **Smoke test.** Before any benchmark, run `mpirun --hostfile <file> --map-by node hostname`
   with the same hostfile as the experiment, then a short mpi4py allreduce.

Hostfiles (`slots=1` gives one rank per node; the first line becomes rank 0):

```text
# hosts.cloud — M1, launched on vm1     # hosts.edge — M2, launched on the Mac
vm1 slots=1                             mac slots=1
vm2 slots=1                             vm1 slots=1
vm3 slots=1                             vm2 slots=1
                                        vm3 slots=1
```

The shared launch options, where `<net>` is the interface or CIDR the job uses (the VM subnet for M1,
the overlay for M2):

```bash
MPI="mpirun --map-by node --bind-to none --wdir /opt/sfr \
     --mca btl tcp,self --mca btl_tcp_if_include <net> --prtemca oob_tcp_if_include <net>"
```

The sweep scripts (`run_scaling_sweep.sh`, `run_weak_scaling.sh`) call `mpirun` without a hostfile,
so they run on a single host only. Run the commands below directly, or add a `HOSTFILE` variable to
those scripts.

## Experiments

**M1: cloud strong and weak scaling (the clean result).** Launch from `vm1` with `hosts.cloud`.
Run pure MPI at r = 1, 2, 3 with `--threads 1`, and hybrid at r × (cores per VM). The baseline T(1)
is 1×1 on `vm1`, not on the Mac. Run IVF-Flat and IVF-SQ8:

```bash
OMP_NUM_THREADS=1 $MPI --hostfile hosts.cloud -x OMP_NUM_THREADS -np 3 .venv/bin/python \
  scripts/run_scaling.py --kind ivf_flat --threads 1 --tag cloud-mpi \
  --out results/raw/multinode_scaling.jsonl
```

Weak scaling works the same way, with `--queries` = 480 × p. The hypothesis: for IVF-Flat, pure-MPI
speedup across VMs exceeds the single-machine 1.52× ceiling because the memory buses add up. If the
VM sizes differ, `compute_s_by_rank` shows the resulting imbalance.

**M2: Mac coordinator, cloud shards (end to end).** Launch from the Mac with `hosts.edge`, which makes
the Mac rank 0 (the coordinator, encoding on the GPU) and puts one shard rank on each VM:

```bash
$MPI --hostfile hosts.edge -np 4 .venv/bin/python scripts/run_bench_mpi.py \
  --index-root indexes/scifact/s3 --shards 3 --schedule pipelined \
  --json-out results/raw/multinode_e2e.jsonl
```

- **Baseline.** Run the same command on the Mac alone (`mpirun -np 4`, no hostfile) and with
  `--schedule sequential`. The comparison isolates the cost of remote shards.
- **Hypothesis.** Throughput stays bounded by the GPU encoder, and the pipelined schedule hides the
  WAN round trip. One MPI round of 16 queries takes about 64–96 ms to encode (4–6 ms per query),
  which is longer than a typical 20–40 ms Mac-to-cloud RTT. Latency per query rises by about one
  RTT. Sweep `--encode-queue-depth`, which needed a value above 3 on one machine.
- **Stragglers (E05).** Delay one VM only with `scripts/wan_emulation.sh apply <iface> 50ms` on that
  VM, sweep `--timeout-s 0 0.10 0.05 0.02`, and report p99 latency against recall.

**M3: RTT sensitivity (E04).** On the VMs, sweep `scripts/wan_emulation.sh apply <iface> {0,5,25}ms`.
netem delays egress only, so applying it on every VM adds twice the delay to the RTT. Run M1's
r = 3 configuration at `--batch 120` and `--batch 960` for each delay. Record the RTT with `ping`
instead of trusting the label, then fit β. The Mac-to-VM link in M2 supplies one more real RTT
point.

## Reporting rules

- Tag every row with its topology (`--tag cloud-mpi`, `cloud-hybrid`, `rtt-25ms` and so on; M2 rows
  go in a separate file), and never mix these results into the single-machine tables or figures.
- Use a warm-up and at least 5 repetitions (the kernel's default), plus 3 launches per configuration,
  and report medians. Cloud VMs have noisy neighbours, so record CPU steal from `vmstat` during runs.
- Check the recall in every row. The two-phase kernel must return the sequential result for every r;
  a difference other than ties means misconfiguration, not a scaling effect.
- Three VMs give at most three points on a clean curve. State that next to the curve.

## What this setup does not show

- **Fault tolerance.** MPI aborts the whole job if one node drops out, for example the Mac going to
  sleep. This is a benchmark harness, not a deployment. A real edge–cloud service needs an RPC layer
  with per-shard timeouts and the acknowledgement handshake that E05 lists as not implemented.
- **Data locality.** The M2 coordinator loads every shard to build its exact reference and the BM25
  reranker, so M2 measures latency and throughput, not data staying in one place.
- **Scaling beyond three workers.** A larger node count, and shards weighted by node speed, need
  more machines than this testbed has.
