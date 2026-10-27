#!/usr/bin/env bash
# Strong scaling across containers: one MPI rank per container over TCP, compared
# with the same rank counts inside a single container (shared memory).
#
#   bash scripts/run_scaling_docker.sh [kinds] [queries]
#   bash scripts/run_scaling_docker.sh ivf_flat 1920
#
# Sized as a light simulation for a laptop: 4 containers, up to 4 ranks.
#
# Results: results/raw/docker/scaling_docker_<kind>.jsonl, one row per launch and topology,
# tagged docker-per-rank-tcp or docker-1container-shm.
#
# The run stops before the next configuration if the host runs short of memory
# (free memory below MIN_FREE_PCT percent, or more than MAX_SWAP_MB of swap in use).
# All containers run on one host: this emulates multi-node communication, not the
# per-node memory bandwidth of a real cluster.
set -euo pipefail
cd "$(dirname "$0")/.."

KINDS="${1:-ivf_flat}"
QUERIES="${2:-1920}"
CONFIGS="${CONFIGS:-1x1 2x1 4x1 2x2}"
REPEATS="${REPEATS:-3}"   # independent launches per configuration
MIN_FREE_PCT="${MIN_FREE_PCT:-20}"
MAX_SWAP_MB="${MAX_SWAP_MB:-1700}"
COMPOSE="docker compose -f docker/compose.scaling.yml"
MPI_NET=(--mca btl_tcp_if_include eth0 --mca oob_tcp_if_include eth0)

step() { printf '\n\033[1m▶ %s\033[0m\n' "$*"; }

# macOS-specific: memory_pressure reports system-wide free memory, sysctl the swap.
resources_ok() {
  local free swap
  free=$(memory_pressure 2>/dev/null | awk -F': ' '/free percentage/ {gsub("%","",$2); print int($2)}')
  swap=$(sysctl -n vm.swapusage | awk '{for (i=1;i<=NF;i++) if ($i=="used") {v=$(i+2); sub("M","",v); print int(v)}}')
  echo "  host: ${free:-?}% memory free, ${swap:-?} MB swap used, load $(sysctl -n vm.loadavg | awk '{print $2}')"
  [[ -z "$free" || "$free" -ge "$MIN_FREE_PCT" ]] && [[ -z "$swap" || "$swap" -le "$MAX_SWAP_MB" ]]
}

mkdir -p indexes/trec_covid_scaling_docker results/raw/docker
[[ -f indexes/trec_covid/s1/shard_0000/vectors.npy ]] || {
  echo "missing indexes/trec_covid/s1 (vectors.npy, ids.npy)" >&2; exit 2; }

step "Checking host resources"
resources_ok || { echo "Host resources already limited; not starting." >&2; exit 3; }

step "Building the slim scaling image"
docker build -f docker/Dockerfile.scaling -t sharded-faiss-scaling:local docker/

step "Starting 4 node containers"
$COMPOSE up -d
trap '$COMPOSE down' EXIT

step "Waiting for sshd on every node"
for i in $(seq 2 4); do
  for attempt in $(seq 1 30); do
    if $COMPOSE exec -T node-1 ssh -o ConnectTimeout=2 "node-$i" true 2>/dev/null; then
      echo "  node-$i reachable"; break
    fi
    [[ "$attempt" -eq 30 ]] && { echo "  node-$i unreachable" >&2; exit 1; }
    sleep 1
  done
done

tcp_run() {  # one rank per container, TCP only
  local hosts; hosts=$(seq -s, -f "node-%g:1" 1 "$1")
  $COMPOSE exec -T node-1 mpirun --host "$hosts" -np "$1" --bind-to none \
    --mca btl tcp,self "${MPI_NET[@]}" -x PYTHONPATH -x OMP_NUM_THREADS="$2" \
    python "${@:3}" --tag docker-per-rank-tcp
}
shm_run() {  # control: the same ranks inside one container, shared memory
  $COMPOSE exec -T node-1 mpirun -np "$1" --oversubscribe --bind-to none \
    --mca btl self,vader -x OMP_NUM_THREADS="$2" \
    python "${@:3}" --tag docker-1container-shm
}

for kind in $KINDS; do
  out="/out/scaling_docker_${kind}.jsonl"
  [[ "${APPEND:-0}" == 1 ]] || : > "results/raw/docker/scaling_docker_${kind}.jsonl"
  for rep in $(seq 1 "$REPEATS"); do
    for cfg in $CONFIGS; do
      ranks="${cfg%x*}"; threads="${cfg#*x}"
      common=(scripts/run_scaling.py --kind "$kind" --threads "$threads" --queries "$QUERIES"
              --cache /cache --out "$out")
      step "$kind launch $rep/$REPEATS r=$ranks t=$threads"
      resources_ok || { echo "Stopping: host resources are limited." >&2; exit 4; }
      # Alternate which topology runs first so neither always inherits the other's
      # warm page cache or CPU frequency state.
      if (( rep % 2 )); then
        tcp_run "$ranks" "$threads" "${common[@]}"; shm_run "$ranks" "$threads" "${common[@]}"
      else
        shm_run "$ranks" "$threads" "${common[@]}"; tcp_run "$ranks" "$threads" "${common[@]}"
      fi
    done
  done
done
step "Done"
