#!/usr/bin/env bash
# Weak scaling of the retrieval kernel: the query workload grows with the number of
# processing elements (QUERIES_PER_PE queries per element) over the same corpus.
#
#   bash scripts/run_weak_scaling.sh [kind] [queries_per_pe] [out.jsonl]
#
# Weak-scaling efficiency is T(1)/T(p) for the per-element workload: 1.0 means the
# time stays constant as both work and processing elements grow.
set -euo pipefail
cd "$(dirname "$0")/.."

KIND="${1:-ivf_flat}"
PER_PE="${2:-480}"   # multiple of the 120-query batch, so every p gives whole batches
OUT="${3:-results/raw/weak_scaling_${KIND}.jsonl}"
PY="${PY:-.venv/bin/python}"
CONFIGS="${CONFIGS:-1x1 1x2 1x4 1x6 1x8 1x10 2x1 4x1 6x1 8x1 10x1 2x2 2x3 2x4 2x5}"

mkdir -p "$(dirname "$OUT")"
[[ "${APPEND:-0}" == 1 ]] || : > "$OUT"
export KMP_DUPLICATE_LIB_OK=TRUE   # torch is never imported here

for cfg in $CONFIGS; do
  ranks="${cfg%x*}"; threads="${cfg#*x}"
  queries=$(( PER_PE * ranks * threads ))
  OMP_NUM_THREADS="$threads" mpirun --bind-to none -np "$ranks" \
    "$PY" scripts/run_scaling.py --kind "$KIND" --threads "$threads" \
    --queries "$queries" --out "$OUT" --tag weak-scaling
done
