#!/usr/bin/env bash
# Replicated encoders inside the MPI serving pipeline: the coordinator's GPU encodes a
# --gpu-share fraction of the batches and E CPU encoder ranks the rest, against the
# GPU-only pipeline and the sequential schedule. Configurations alternate within each
# repetition so slow drift in machine state does not favour one of them.
#
#   bash scripts/run_pipeline_encoders.sh [index_root] [shards] [queries] [reps] [out.jsonl]
#
# Each configuration is schedule:E:gpu_share:yield, where yield=1 sets Open MPI's
# mpi_yield_when_idle so ranks waiting in a collective release their core. The encode
# queue holds DEPTH batches for every configuration: the coordinator consumes batches
# in order, and with the default depth of 3 its GPU thread stalls whenever it waits
# for a slower CPU-encoded batch. The reference machine is passively cooled and slows
# under sustained all-core load, so runs are separated by COOLDOWN seconds and the
# configuration order is reversed on every other repetition to cancel linear drift.
set -euo pipefail
cd "$(dirname "$0")/.."

INDEX_ROOT="${1:-indexes/scifact/s4}"
SHARDS="${2:-4}"
QUERIES="${3:-400}"
REPS="${4:-3}"
OUT="${5:-results/raw/pipeline_encoders.jsonl}"
PY="${PY:-.venv/bin/python}"
DEPTH="${DEPTH:-32}"
COOLDOWN="${COOLDOWN:-20}"
CONFIGS="${CONFIGS:-sequential:0:1:0 pipelined:0:1:0 sequential:0:1:1 pipelined:0:1:1 pipelined:2:0.6:1 pipelined:2:0.7:1}"

mkdir -p "$(dirname "$OUT")"
[[ "${APPEND:-0}" == 1 ]] || : > "$OUT"
# torch and faiss-cpu each bundle libomp on macOS (docs/failures.md F2, F4).
export KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

read -ra forward <<< "$CONFIGS"
backward=()
for (( i=${#forward[@]}-1; i>=0; i-- )); do backward+=("${forward[i]}"); done
for rep in $(seq 1 "$REPS"); do
  if (( rep % 2 )); then order=("${forward[@]}"); else order=("${backward[@]}"); fi
  for cfg in "${order[@]}"; do
    sleep "$COOLDOWN"
    IFS=: read -r schedule enc share yield <<< "$cfg"
    echo "== rep $rep $cfg"
    OMPI_MCA_mpi_yield_when_idle="$yield" mpirun --bind-to none -np $((SHARDS + 1 + enc)) \
      "$PY" scripts/run_bench_mpi.py --index-root "$INDEX_ROOT" --shards "$SHARDS" \
      --queries "$QUERIES" --schedule "$schedule" --encoder-ranks "$enc" --gpu-share "$share" \
      --encode-queue-depth "$DEPTH" --json-out "$OUT" 2>&1 | grep -E "results"
  done
done
