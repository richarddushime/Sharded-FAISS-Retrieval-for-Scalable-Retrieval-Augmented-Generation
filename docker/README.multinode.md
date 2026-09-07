# Multi-container MPI topology

One MPI rank per container, ranks communicating over TCP on a private compose
network.

```bash
bash scripts/run_multinode.sh 4 200      # build, start 5 containers, run
docker compose -f docker/compose.multinode.yml down -v
```

## What this changes, and what it does not

| | `docker_mpi_sim.sh` (existing) | `run_multinode.sh` (this) | Real cluster |
|---|---|---|---|
| Containers | 1 | 5 | n/a |
| Hosts | 1 | **1** | many |
| MPI transport | shared memory | **TCP** | TCP over a fabric |
| Process isolation | none (siblings) | separate namespaces | separate machines |
| Latency measured | intra-process | loopback | network |
| Supports a multi-node claim | no | **no** | yes |

**This is not a multi-node deployment.** All five containers share one host
kernel, one memory system and a loopback path. Latency here is not network
latency. Results from this topology must not be reported as cluster results, and
the report's Mapping section still states that every rank runs on a single
machine.

## Why it is still worth running

The report notes that the collective/point-to-point protocol mismatch is masked
by Open MPI's eager protocol under shared-memory transport: the payload is
buffered without the receiver synchronising, so unmatched messages produce no
visible failure. **That masking is a property of the transport.** Running the
same ranks over TCP is the cheapest available way to exercise the other side of
that prediction without provisioning hardware.

This is the one experiment this topology can support that the single-container
path cannot.

## How it works

`Dockerfile.multinode` extends the single-container image with `openssh-server`
and `openssh-client`. Open MPI's default launcher shells into each host in the
hostfile, so without SSH the ranks cannot span containers.

`run_multinode.sh` starts the peers, waits for `sshd`, writes a hostfile listing
`coordinator` first (so rank 0 lands there, as `MpiTopology` assumes) followed by
`shard-1..N` at one slot each, builds the corpus and indexes once into a shared
volume, then launches `mpirun --hostfile`. It ends by printing which host each
rank actually ran on, so the topology is verifiable rather than assumed.

`--mca btl tcp,self` is set in both the image and the launch command. Without it
Open MPI may select shared memory for co-located containers, which would make
this topology behave exactly like the single-container one.

## Security

`Dockerfile.multinode` generates one SSH keypair at build time and installs it as
both identity and `authorized_keys`, so every container trusts every other. That
is what removes interactive setup from a disposable topology.

The image therefore **embeds a private key**. `compose.multinode.yml` publishes
no ports, so `sshd` is reachable only from sibling containers on the private
network. Do not push this image to a registry, and do not run it on a host where
the compose network is reachable from outside.

## Shard count

`compose.multinode.yml` declares four shard services explicitly, because compose
has no clean way to template a variable number of named hosts that MPI can
resolve. For a different shard count, regenerate the service list and hostfile —
`run_multinode.sh` refuses any value other than 4 rather than launching a
topology that does not match the file.

## Path to a genuine multi-node result

In increasing order of effort: plain VMs with a hostfile (lowest effort, and the
easiest place to add `tc/netem` for the RTT sweep the scaling law needs); Docker
Swarm or compose across hosts; Kubernetes with the Kubeflow MPI Operator. All
three replace the *hosts* row of the table above; nothing in this directory does.
