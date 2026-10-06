#!/usr/bin/env bash
# Strong-scaling sweep: pure OpenMP, pure MPI and hybrid MPI+OpenMP on one host.
#
#   bash scripts/run_scaling_sweep.sh [kind] [queries] [out.jsonl]
#
# Configurations are ranks x threads; p = ranks*threads never exceeds the 10
# cores of the reference machine, so no configuration oversubscribes it.
set -euo pipefail
cd "$(dirname "$0")/.."

KIND="${1:-ivf_flat}"
QUERIES="${2:-3840}"
OUT="${3:-results/raw/scaling_${KIND}.jsonl}"
PY="${PY:-.venv/bin/python}"
# Each run starts a fresh result file so repeated runs cannot duplicate rows;
# APPEND=1 adds to an existing file instead (e.g. to fill in missing configurations).
mkdir -p "$(dirname "$OUT")"
[[ "${APPEND:-0}" == 1 ]] || : > "$OUT"
CONFIGS="${CONFIGS:-1x1 1x2 1x3 1x4 1x5 1x6 1x8 1x10 2x1 3x1 4x1 5x1 6x1 8x1 10x1 2x2 2x3 2x4 2x5 4x2 5x2}"

# torch is never imported here, so the dual-OpenMP-runtime hazard documented in
# the README does not arise; the guard only silences libomp's duplicate check.
export KMP_DUPLICATE_LIB_OK=TRUE

for cfg in $CONFIGS; do
  ranks="${cfg%x*}"
  threads="${cfg#*x}"
  # Binding is unsupported on macOS and would pin every OpenMP thread of a rank
  # to one core elsewhere; leave placement to the OS scheduler.
  OMP_NUM_THREADS="$threads" mpirun --bind-to none -np "$ranks" \
    "$PY" scripts/run_scaling.py --kind "$KIND" --threads "$threads" \
    --queries "$QUERIES" --out "$OUT"
done
