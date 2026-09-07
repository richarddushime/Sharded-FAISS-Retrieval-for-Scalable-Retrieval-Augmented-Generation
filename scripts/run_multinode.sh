#!/usr/bin/env bash
# run_multinode.sh — one MPI rank per container, ranks connected over TCP.
#
#   bash scripts/run_multinode.sh [SHARDS] [QUERIES]
#   bash scripts/run_multinode.sh 4 200
#
# This is NOT a multi-node run. Every container sits on one host; what differs
# from scripts/docker_mpi_sim.sh is the MPI transport (TCP over a compose
# network instead of shared memory). See docker/README.multinode.md.
#
# Steps: build both images, start the peers, wait for sshd, build indexes once
# into the shared volume, then launch mpirun from the coordinator across a
# hostfile naming every container.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

SHARDS="${1:-4}"
QUERIES="${2:-200}"
DATASET="${BEIR_DATASET:-scifact}"
COMPOSE="docker compose -f docker/compose.multinode.yml"
NP=$((SHARDS + 1))

if [[ "$SHARDS" -ne 4 ]]; then
  echo "docker/compose.multinode.yml declares 4 shard services." >&2
  echo "For SHARDS=$SHARDS, regenerate it or edit the service list." >&2
  exit 2
fi

step() { printf '\n\033[1m▶ %s\033[0m\n' "$*"; }

step "Building images"
# The multinode image is FROM the single-container image, so that must exist first.
docker build -f docker/Dockerfile -t sharded-faiss-retrieval:local .
docker build -f docker/Dockerfile.multinode -t sharded-faiss-retrieval:multinode .

step "Starting $NP containers (1 coordinator + $SHARDS shards)"
$COMPOSE up -d

step "Waiting for sshd on every peer"
for i in $(seq 1 "$SHARDS"); do
  for attempt in $(seq 1 30); do
    if $COMPOSE exec -T coordinator ssh -o ConnectTimeout=2 "shard-$i" true 2>/dev/null; then
      echo "  shard-$i reachable"; break
    fi
    [[ "$attempt" -eq 30 ]] && { echo "  shard-$i unreachable after 30 attempts" >&2; exit 1; }
    sleep 1
  done
done

step "Writing hostfile"
# One slot per container. Listed coordinator-first so rank 0 lands there, which
# is what MpiTopology assumes (rank 0 = coordinator, ranks 1..S = shards).
{
  echo "coordinator slots=1"
  for i in $(seq 1 "$SHARDS"); do echo "shard-$i slots=1"; done
} > /tmp/mpi_hostfile
$COMPOSE exec -T coordinator bash -c 'cat > /app/hostfile' < /tmp/mpi_hostfile
$COMPOSE exec -T coordinator cat /app/hostfile

step "Preparing corpus and indexes in the shared volume"
$COMPOSE exec -T coordinator bash -lc "
  set -e
  [[ -f data/${DATASET}.jsonl ]] || python scripts/ingest_beir.py --dataset ${DATASET} --out data/${DATASET}.jsonl
  [[ -d indexes/${DATASET}/s${SHARDS} ]] || python scripts/build_index.py \
      --input-jsonl data/${DATASET}.jsonl --out indexes/${DATASET}/s${SHARDS} \
      --shards ${SHARDS} --index-kind ivf_flat --omp-threads 2
"

step "Running the pipeline across $NP containers"
# --mca btl tcp,self forces the TCP path even though the peers are co-located;
# without it Open MPI may fall back to shared memory and the topology would be
# indistinguishable from the single-container run.
$COMPOSE exec -T coordinator bash -lc "
  mpirun --hostfile /app/hostfile -np ${NP} \
    --mca btl tcp,self --mca pml ob1 \
    --allow-run-as-root \
    python scripts/run_bench_mpi.py \
      --index-root indexes/${DATASET}/s${SHARDS} \
      --shards ${SHARDS} --queries ${QUERIES} \
      --mpi-batch 16 --merge-threads 4 --use-rerank --omp-threads 2
"

step "Where each rank actually ran"
$COMPOSE exec -T coordinator bash -lc "
  mpirun --hostfile /app/hostfile -np ${NP} --mca btl tcp,self --allow-run-as-root \
    bash -c 'echo \"  rank \$OMPI_COMM_WORLD_RANK on \$(hostname)\"'
" | sort

cat <<SUMMARY

Done. Tear down with:
  $COMPOSE down -v

Note: all containers ran on one host. This exercises the TCP transport, not a
network fabric, and does not support a multi-node claim.
SUMMARY
