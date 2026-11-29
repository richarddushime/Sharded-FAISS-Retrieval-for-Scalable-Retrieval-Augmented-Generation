# Multi-node runs: three cloud VMs with a Mac coordinator

**Status: runbook. Nothing here has been measured yet.**

Every committed result comes from one laptop ([single_machine_limits.md](single_machine_limits.md)).
This runbook runs the existing MPI programs on four machines. No code changes are needed:
`scripts/run_scaling.py` and `scripts/run_bench_mpi.py` are plain MPI programs, so identical
software, identical paths and a hostfile are enough.

| Node | Role |
|---|---|
| `vm1`, `vm2`, `vm3` (cloud, Linux) | Workers: hold the shards and run the search |
| Mac, Apple M4 | Coordinator in M2: encodes on its GPU, merges and reranks. Prepares the data for all runs |

| Run | Launched from | Measures | Tests |
|---|---|---|---|
| M1 | `vm1` | Strong and weak scaling of the two-phase kernel across the VMs | Whether pure MPI overtakes OpenMP once each rank has its own memory bus (single machine: IVF-Flat 1.52× under MPI) |
| M2 | Mac | The serving pipeline with remote shards, and the straggler timeout (E05) | Whether pipelining hides the WAN round trip; recall vs p99 under a slow shard |
| M3 | `vm1` | M1's r = 3 run under added network delay (E04) | The cost per round trip |

**Why M1 leaves the Mac out.** The kernel's messages are small (per batch of 120 queries:
184 KB broadcast, 23 KB and 14 KB per rank for the two all-gathers and gathers), so its cost is
set by latency. A 3,840-query pass makes 32 batches × 5 collectives = 160 latency-bound steps,
about 0.16 s at 1 ms RTT (VMs in one region) and 5 s at 30 ms (Mac to cloud), against a 0.34 s
sequential IVF-Flat pass on the M4. Where a WAN link is involved, raise `--batch` (for example to
960) and report it with every result.

## Before you start

- **Three Ubuntu 24.04 VMs** in one region and one private subnet, each with at least 4 vCPUs and
  8 GB RAM, ideally the same size (unequal VMs show up as imbalance in `compute_s_by_rank`). The
  security group must allow **all TCP between the VMs**: Open MPI opens connections in both
  directions on arbitrary ports. Keep MPI ports closed to the internet.
- **Your SSH key** installed on the VMs by the cloud provider.
- **A Tailscale (or WireGuard) account** for M2, which puts the Mac, behind NAT, on one network
  with the VMs.
- **The Mac's versions**, which every VM must match: Open MPI 5.0.9, Python 3.14, mpi4py 4.1.1,
  NumPy 2.4.4, faiss-cpu 1.13.2. Check them with:

  ```bash
  mpirun --version | head -1
  .venv/bin/python -c "import sys, mpi4py, numpy, faiss; print(sys.version.split()[0], mpi4py.__version__, numpy.__version__, faiss.__version__)"
  ```

Commands below say where to run them: **[Mac]**, **[each VM]** or **[vm1]**.

## Step 1 — SSH from the Mac into each VM

**[Mac]** Add the VMs to `~/.ssh/config` (public IPs from the cloud console):

```text
Host vm1
  HostName <vm1-public-ip>
  User ubuntu
  IdentityFile ~/.ssh/<your-key>
Host vm2
  HostName <vm2-public-ip>
  User ubuntu
  IdentityFile ~/.ssh/<your-key>
Host vm3
  HostName <vm3-public-ip>
  User ubuntu
  IdentityFile ~/.ssh/<your-key>
```

```bash
for h in vm1 vm2 vm3; do ssh $h 'hostname; nproc; free -g | head -2'; done
```

Note each VM's private IP (`ssh vm1 'ip -br addr'`) and the subnet, for example `10.0.0.0/24`.

## Step 2 — Install Open MPI 5.0.9 on each VM

The Mac runs Open MPI 5.0.9, and Open MPI requires the same version on every node; Ubuntu's
package is older, so build it from source.

**[each VM]** (`ssh vm1`, then repeat on vm2 and vm3; the build takes about 10 minutes):

```bash
sudo apt-get update
sudo apt-get install -y build-essential wget bzip2 rsync
wget https://download.open-mpi.org/release/open-mpi/v5.0/openmpi-5.0.9.tar.bz2
tar xjf openmpi-5.0.9.tar.bz2 && cd openmpi-5.0.9
./configure --prefix=/opt/openmpi --disable-mpi-fortran
make -j"$(nproc)" && sudo make install
cd ~
```

`mpirun` starts remote daemons over non-interactive SSH, which stops reading `~/.bashrc` at its
"If not running interactively" guard. Put the paths **at the top** of `~/.bashrc`:

```bash
{ printf 'export PATH=/opt/openmpi/bin:$PATH\nexport LD_LIBRARY_PATH=/opt/openmpi/lib:$LD_LIBRARY_PATH\n'
  cat ~/.bashrc; } > ~/.bashrc.new && mv ~/.bashrc.new ~/.bashrc
```

**[Mac]** Check that a non-interactive login finds it on every VM:

```bash
for h in vm1 vm2 vm3; do ssh $h 'mpirun --version | head -1; which prted'; done
```

## Step 3 — Put the project at the same path everywhere

`mpirun` runs one command line on every host, so the checkout and its virtualenv must sit at the
same path on all nodes: `/opt/sfr`.

**[Mac]** Link the repository there:

```bash
sudo ln -s "$(pwd)" /opt/sfr          # run from the repository root
```

**[each VM]** Create the directory:

```bash
sudo mkdir -p /opt/sfr && sudo chown "$USER" /opt/sfr
```

**[Mac]** Copy the working tree (code only; data comes in step 7). Copying rather than cloning
makes the VMs run exactly the code on the Mac, including uncommitted changes:

```bash
for h in vm1 vm2 vm3; do
  rsync -a --delete --exclude .git --exclude .venv --exclude data --exclude indexes \
    --exclude .cache --exclude results/raw/multinode_\* /opt/sfr/ $h:/opt/sfr/
done
```

Repeat this whenever the code changes.

## Step 4 — Python environment on each VM

The VMs never encode, so they need neither torch nor sentence-transformers.

**[each VM]**

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh && source ~/.local/bin/env
cd /opt/sfr
uv venv --python 3.14 .venv
uv pip install --python .venv/bin/python numpy==2.4.4 faiss-cpu==1.13.2 mpi4py==4.1.1 pyyaml tqdm
uv pip install --python .venv/bin/python --no-deps -e .
.venv/bin/python -c "from mpi4py import MPI; print(MPI.Get_library_version().splitlines()[0])"
```

The last line must print `Open MPI v5.0.9`. If it names another MPI, rebuild mpi4py against
`/opt/openmpi`: `MPICC=/opt/openmpi/bin/mpicc uv pip install --python .venv/bin/python --reinstall --no-binary mpi4py mpi4py==4.1.1`.

## Step 5 — Let the VMs reach each other

M1 is launched from `vm1`, which must reach `vm2` and `vm3` by name and by SSH without a prompt.

**[each VM]** Add the private IPs to `/etc/hosts`:

```bash
sudo tee -a /etc/hosts <<'EOF'
<vm1-private-ip> vm1
<vm2-private-ip> vm2
<vm3-private-ip> vm3
EOF
```

**[Mac]** Give `vm1` its own key and authorise it on `vm2` and `vm3`; record their host keys so
the first `mpirun` does not stop at a prompt:

```bash
ssh vm1 'test -f ~/.ssh/id_ed25519 || ssh-keygen -t ed25519 -N "" -f ~/.ssh/id_ed25519'
for h in vm2 vm3; do ssh vm1 'cat ~/.ssh/id_ed25519.pub' | ssh $h 'cat >> ~/.ssh/authorized_keys'; done
ssh vm1 'ssh-keyscan -H vm1 vm2 vm3 >> ~/.ssh/known_hosts 2>/dev/null; ssh vm2 hostname; ssh vm3 hostname'
```

Use a new key, never the one baked into `docker/Dockerfile.multinode`.

## Step 6 — MPI smoke test

**[vm1]** Create the hostfile (one rank per node; the first line is rank 0) and the launch
command, with your private subnet in place of `10.0.0.0/24`:

```bash
cd /opt/sfr
printf 'vm1 slots=1\nvm2 slots=1\nvm3 slots=1\n' > hosts.cloud
NET=10.0.0.0/24
MPI="mpirun --hostfile hosts.cloud --map-by node --bind-to none --mca pml ob1 \
  --mca btl tcp,self --mca btl_tcp_if_include $NET --prtemca oob_tcp_if_include $NET"

$MPI -np 3 hostname
$MPI -np 3 .venv/bin/python -c "
from mpi4py import MPI; import socket
c = MPI.COMM_WORLD
print(c.Get_rank(), socket.gethostname(), c.allreduce(c.Get_rank()), MPI.Get_library_version().split(',')[0])"
```

Expect three different hostnames, `3` as every allreduce result, and `Open MPI v5.0.9` from every
rank. Put the `NET` and `MPI` lines in `~/.bashrc` on vm1 (after the guard) so later sessions have
them.

## Step 7 — Prepare the data on the Mac

**[Mac]** M1 needs the trec-covid embeddings at `indexes/trec_covid/s1/shard_0000/vectors.npy`.
Recover them exactly from the strong-scaling cache rather than re-embedding: re-embedded vectors
differ slightly and no longer match the cached quantizer and ground truth that `run_scaling.py`
reuses.

```bash
OMP_NUM_THREADS=4 KMP_DUPLICATE_LIB_OK=TRUE .venv/bin/python scripts/recover_trec_covid_vectors.py
```

It checks the ids against `ids.npy` and the exact top-10 against the cached ground truth, and
writes nothing if either differs.

**[Mac]** M2 needs scifact in three shards, one per VM:

```bash
OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE HF_HUB_OFFLINE=1 .venv/bin/python scripts/build_index.py \
  --input-jsonl data/scifact.jsonl --out indexes/scifact/s3 --shards 3 --index-kind ivf_flat
```

## Step 8 — Copy the data to the VMs

There is no shared filesystem. Every rank of the kernel memory-maps the full vector file and keeps
its own documents; every rank reads the trained quantizer that rank 0 would otherwise write, so it
must be present beforehand on every VM.

**[Mac]**

```bash
for h in vm1 vm2 vm3; do
  rsync -aR indexes/trec_covid/s1/shard_0000/ids.npy indexes/trec_covid/s1/shard_0000/vectors.npy \
    indexes/trec_covid_scaling/*_trained.index indexes/trec_covid_scaling/gt_q*_k10.npy \
    indexes/scifact/s3 $h:/opt/sfr/
done
```

That is about 300 MB per VM. Each VM builds its per-rank shard cache
(`indexes/trec_covid_scaling/r<R>/shard_<i>/`) on its first run, before the timed passes.

## Step 9 — M1: strong scaling across the VMs

**[vm1]** Each run appends one row with five timed passes after a warm-up. The loop covers the
single-node baseline (1×1), pure MPI on 2 and 3 VMs, OpenMP on one VM (1×t) and hybrid (3×t),
for IVF-Flat and IVF-SQ8, in three launches with 20 s pauses:

```bash
cd /opt/sfr
T=$(nproc)
OUT=results/raw/multinode_scaling.jsonl
for launch in 1 2 3; do
  for kind in ivf_flat ivf_sq8; do
    for cfg in 1x1 2x1 3x1 1x$T 3x$T; do
      r=${cfg%x*}; t=${cfg#*x}
      OMP_NUM_THREADS=$t $MPI -x OMP_NUM_THREADS -np $r .venv/bin/python scripts/run_scaling.py \
        --kind $kind --threads $t --tag cloud --out $OUT
      sleep 20
    done
  done
done
```

Weak scaling uses the same command with 480 queries per processing element:
`--queries $((480 * r * t)) --tag cloud-weak`.

During the runs, watch CPU steal in a second session: `vmstat 5` on each VM (`st` column). Note
anything above a few percent with the results.

## Step 10 — Bring the results back and check them

**[Mac]**

```bash
rsync -a vm1:/opt/sfr/results/raw/multinode_scaling.jsonl results/raw/
.venv/bin/python - <<'EOF'
import collections, json, statistics as st
rows = [json.loads(l) for l in open("results/raw/multinode_scaling.jsonl")]
runs = collections.defaultdict(list)
for r in rows:
    runs[(r["topology"], r["kind"], r["ranks"], r["threads"], r["queries"])].append(r)
for (topo, kind, ranks, threads, q), rs in sorted(runs.items()):
    t = st.median(r["wall_median_s"] for r in rs)
    base = runs.get((topo, kind, 1, 1, q))
    speedup = st.median(r["wall_median_s"] for r in base) / t if base else float("nan")
    print(f"{topo:10} {kind:8} {ranks}x{threads:<3} T={t:.3f}s  speedup={speedup:.2f}  "
          f"recall={sorted({round(r['recall_at_k'], 4) for r in rs})}  launches={len(rs)}")
EOF
```

- **Recall** must match the r = 1 value up to ties among duplicate abstracts (0.952 vs 0.950 for
  IVF-Flat on the M4). Any other difference means misconfiguration, not a scaling effect.
- **Speedup** is against 1×1 on `vm1`, never against the Mac.
- Compare pure MPI at r = 3 with the M4's 1.52× (IVF-Flat) and 3.64× (IVF-SQ8, r = 10).

## Step 11 — M2: Mac coordinator, shards on the VMs

1. **Network.** Install Tailscale on the Mac and the three VMs
   (`curl -fsSL https://tailscale.com/install.sh | sh && sudo tailscale up` on each VM) and log
   them into one tailnet. Check `tailscale ping vm1` from the Mac. Use the names `tailscale status`
   shows in `~/.ssh/config` and below; the VMs' `/etc/hosts` entries from step 5 stay for M1.
2. **Mac settings.** Run `caffeinate -i` in a spare terminal, keep the Mac on power, and allow
   incoming connections for `prted` and `python` when macOS asks. The M4 is fanless and throttles
   under sustained load, so keep the 20 s pauses and alternate the order of configurations
   (A B B A).
3. **Hostfile and launch command** **[Mac]**, with the Mac's own Tailscale name first:

   ```bash
   cd /opt/sfr
   printf '<mac-tailscale-name> slots=1\nvm1 slots=1\nvm2 slots=1\nvm3 slots=1\n' > hosts.edge
   NET=100.64.0.0/10
   MPI="mpirun --hostfile hosts.edge --map-by node --bind-to none --mca pml ob1 \
     --mca btl tcp,self --mca btl_tcp_if_include $NET --prtemca oob_tcp_if_include $NET \
     -x OMP_NUM_THREADS=1 -x KMP_DUPLICATE_LIB_OK=TRUE -x HF_HUB_OFFLINE=1 \
     -x OMPI_MCA_mpi_yield_when_idle=1"
   $MPI -np 4 hostname
   ```

   If `mpirun` tries to SSH into the Mac itself, enable Remote Login in System Settings → General
   → Sharing.
4. **Runs.** Pipelined and sequential, remote and local, three times each:

   ```bash
   ARGS="--index-root indexes/scifact/s3 --shards 3 --queries 400 --omp-threads 2"
   for launch in 1 2 3; do
     for sched in pipelined sequential sequential pipelined; do
       $MPI -np 4 .venv/bin/python scripts/run_bench_mpi.py $ARGS --schedule $sched \
         --json-out results/raw/multinode_e2e.jsonl
       OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE HF_HUB_OFFLINE=1 OMPI_MCA_mpi_yield_when_idle=1 \
         mpirun --oversubscribe -np 4 .venv/bin/python scripts/run_bench_mpi.py $ARGS \
         --schedule $sched --json-out results/raw/multinode_e2e_local.jsonl
       sleep 20
     done
   done
   ```

   The coordinator encodes on the GPU (`--omp-threads` applies to the shard ranks). Expect the
   pipelined schedule to hide most of the round trip: encoding a batch of 16 takes 64–96 ms, more
   than a typical 20–40 ms Mac-to-cloud RTT. If the GPU thread stalls, raise
   `--encode-queue-depth` (it needed more than 3 on one machine).
5. **Stragglers (E05).** Slow one shard down and sweep the timeout. **[vm3]**
   `sudo bash scripts/wan_emulation.sh apply tailscale0 50ms`, then **[Mac]**:

   ```bash
   for to in 0 0.10 0.05 0.02; do
     $MPI -np 4 .venv/bin/python scripts/run_bench_mpi.py $ARGS --schedule pipelined \
       --timeout-s $to --json-out results/raw/multinode_straggler.jsonl
   done
   ```

   **[vm3]** `sudo bash scripts/wan_emulation.sh clear tailscale0` afterwards. Report p99 latency
   against recall for each timeout.

## Step 12 — M3: cost per round trip

**[each VM]** Add delay to the private interface (`ip -br addr` shows its name, for example
`ens5`). netem delays outgoing packets only, so a delay on every VM adds twice the value to each
VM-to-VM round trip:

```bash
sudo bash /opt/sfr/scripts/wan_emulation.sh apply ens5 5ms     # then 25ms; clear at the end
```

**[vm1]** Measure the real RTT (`ping -c 20 vm2`), then run the r = 3 configuration at two batch
sizes for each delay, including 0:

```bash
for batch in 120 960; do
  OMP_NUM_THREADS=1 $MPI -x OMP_NUM_THREADS -np 3 .venv/bin/python scripts/run_scaling.py \
    --kind ivf_flat --threads 1 --batch $batch --queries 3840 --tag rtt-<ms>ms \
    --out results/raw/multinode_rtt.jsonl
done
```

The prediction to test: with `--batch 120`, wall time grows by about 160 × RTT; with
`--batch 960`, by about 20 × RTT. **[each VM]** Clear the delay afterwards:
`sudo bash /opt/sfr/scripts/wan_emulation.sh clear ens5`.

## Reporting rules

- Keep these results in their own files (`results/raw/multinode_*.jsonl`) with their `--tag`;
  never mix them into the single-machine tables or figures.
- Report medians of the three launches (each launch already takes the median of five passes),
  the batch size, the measured RTT, and the VM type.
- Three VMs give at most three points on a curve; say so next to it.

## What this setup does not show

- **Fault tolerance.** MPI aborts the job if one node drops out (for example the Mac sleeping).
  This is a benchmark harness, not a service.
- **Data locality.** The M2 coordinator loads every shard for its exact reference and BM25, so M2
  measures latency and throughput, not where the data lives.
- **More than three workers**, or shards weighted by node speed.

## Cleanup

Clear any netem delay, then stop or delete the VMs; remove the Tailscale devices you no longer
need. `/opt/sfr` on the Mac is only a symlink (`sudo rm /opt/sfr`).
