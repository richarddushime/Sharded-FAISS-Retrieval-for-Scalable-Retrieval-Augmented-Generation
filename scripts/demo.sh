#!/usr/bin/env bash
# Five-minute live demo: correctness checks, the MPI serving pipeline, and one slice of
# the strong-scaling sweep (OpenMP vs MPI vs hybrid at p=4).
#
#   bash scripts/demo.sh            # or: make demo
#
# Needs indexes/scifact/s4 and indexes/trec_covid_scaling (built by `make full` and the
# first `make scaling`). Writes nothing under results/: scaling rows go to a temp file.
set -euo pipefail
cd "$(dirname "$0")/.."

PY="${PY:-.venv/bin/python}"
# torch and faiss-cpu each bundle libomp on macOS (docs/failures.md F2, F4); the
# serving step loads both, so it runs FAISS single-threaded.
export KMP_DUPLICATE_LIB_OK=TRUE HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

for need in indexes/scifact/s4 indexes/trec_covid_scaling; do
  [[ -d "$need" ]] || { echo "missing $need — see the header of $0" >&2; exit 1; }
done

step() { printf '\n\033[1m== %s\033[0m\n' "$1"; }

step "1/3  Correctness: sharded top-k equals unsharded top-k (offline, seeded vectors)"
"$PY" -m pytest -q tests/test_sharded_equivalence.py tests/test_merge_topk.py \
  tests/test_partition.py 2>&1 | tail -1

step "2/3  Serving path: 4 shard ranks + coordinator, pipelined (encode | search | merge | rerank)"
OMP_NUM_THREADS=1 mpirun --bind-to none -np 5 "$PY" scripts/run_bench_mpi.py \
  --index-root indexes/scifact/s4 --shards 4 --queries 200 --schedule pipelined 2>&1 \
  | grep -E "results"
# The driver's "pipeline report" line is omitted: its speedup is the stage-sum/wall
# estimate, which overstates the gain; the paper measures sequential against pipelined.

step "3/3  Strong scaling, IVF-Flat on trec-covid (N=171,332): same work, p=4 three ways"
out="$(mktemp -t demo_scaling)"
trap 'rm -f "$out"' EXIT
for cfg in 1x1 1x4 4x1 2x2; do
  ranks="${cfg%x*}"; threads="${cfg#*x}"
  OMP_NUM_THREADS="$threads" mpirun --bind-to none -np "$ranks" "$PY" scripts/run_scaling.py \
    --kind ivf_flat --threads "$threads" --queries 1920 --reps 3 --out "$out" --tag demo \
    2>&1 | grep -E "^\[ivf_flat\]"
done
"$PY" - "$out" <<'EOF'
import json, sys
rows = [json.loads(line) for line in open(sys.argv[1])]
t1 = next(r for r in rows if r["p"] == 1)["wall_median_s"]
for r in rows[1:]:
    print(f"  {r['ranks']} rank(s) x {r['threads']} thread(s): speedup {t1 / r['wall_median_s']:.2f}x")
EOF
