#!/usr/bin/env bash
set -euo pipefail

# One-container MPI simulation: 1 coordinator rank + S shard ranks.
# Usage (inside container): docker_mpi_sim.sh [SHARDS] [extra args to run_bench_mpi.py]
# Example: ./scripts/docker_mpi_sim.sh 4 --queries 100

SHARDS="${1:-4}"
if [[ "${#}" -ge 1 ]]; then
  shift
fi

ROOT="${ROOT:-/app}"
DATA_DIR="${DATA_DIR:-${ROOT}/data}"
INDEX_ROOT="${INDEX_ROOT:-${ROOT}/indexes/toy/s${SHARDS}}"
TOY_N="${TOY_N:-3000}"

export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"

mkdir -p "${DATA_DIR}" "${INDEX_ROOT}"

TOY_JSONL="${DATA_DIR}/toy.jsonl"
if [[ ! -s "${TOY_JSONL}" ]]; then
  python "${ROOT}/scripts/make_toy_dataset.py" --out "${TOY_JSONL}" --n "${TOY_N}"
fi

if [[ ! -f "${INDEX_ROOT}/shard_0000/faiss.index" ]]; then
  python "${ROOT}/scripts/build_index.py" \
    --input-jsonl "${TOY_JSONL}" \
    --out "${INDEX_ROOT}" \
    --shards "${SHARDS}" \
    --index-kind flat
fi

NP=$((SHARDS + 1))
exec mpirun \
  --allow-run-as-root \
  --oversubscribe \
  -np "${NP}" \
  python "${ROOT}/scripts/run_bench_mpi.py" \
  --index-root "${INDEX_ROOT}" \
  --shards "${SHARDS}" \
  "$@"
