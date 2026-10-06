#!/usr/bin/env bash
# Pipeline (task-parallel) speedup: the same four stages run sequentially and
# pipelined, in standalone and MPI modes, with the encoder warmed up before timing.
#
#   bash scripts/run_pipeline_speedup.sh [index_root] [shards] [queries] [reps] [out.jsonl]
set -euo pipefail
cd "$(dirname "$0")/.."

INDEX_ROOT="${1:-indexes/scifact/s4}"
SHARDS="${2:-4}"
QUERIES="${3:-400}"
REPS="${4:-3}"
OUT="${5:-results/raw/pipeline_speedup.jsonl}"
PY="${PY:-.venv/bin/python}"
# Each run starts a fresh result file so repeated runs cannot duplicate rows;
# APPEND=1 adds to an existing file instead (e.g. to fill in missing configurations).
mkdir -p "$(dirname "$OUT")"
[[ "${APPEND:-0}" == 1 ]] || : > "$OUT"

# torch and faiss-cpu each bundle libomp on macOS; with both in one process more
# than one OpenMP thread livelocks or crashes (docs/failures.md F2, F4).
export KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

common=(--index-root "$INDEX_ROOT" --shards "$SHARDS" --queries "$QUERIES" --json-out "$OUT")
for rep in $(seq 1 "$REPS"); do
  for schedule in sequential pipelined; do
    echo "== rep $rep standalone $schedule"
    "$PY" scripts/run_bench_mpi.py "${common[@]}" --schedule "$schedule" 2>&1 | grep -E "results|pipeline report"
    echo "== rep $rep mpi $schedule"
    mpirun --bind-to none -np $((SHARDS + 1)) \
      "$PY" scripts/run_bench_mpi.py "${common[@]}" --schedule "$schedule" 2>&1 | grep -E "results|pipeline report"
  done
done
