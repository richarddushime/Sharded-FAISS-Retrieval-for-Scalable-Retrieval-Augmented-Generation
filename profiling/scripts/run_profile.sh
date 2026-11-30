#!/usr/bin/env bash
# run_profile.sh — deterministic call-graph profile of the retrieval pipeline.
#
# Why not gprof: gprof instruments compiled binaries via -pg at build time. This
# application is pure Python (0 compiled sources) and FAISS is consumed as a
# prebuilt wheel, so there is nothing for gprof to instrument without rebuilding
# FAISS from source. cProfile is the deterministic equivalent for this stack,
# and gprof2dot -- the visualisation tool the profiling plan calls for --
# consumes its pstats output natively. See profiling/README.md.
#
#   bash profiling/scripts/run_profile.sh [SHARD_COUNTS] [QUERIES]
#   bash profiling/scripts/run_profile.sh "1 2 4" 200
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

SHARD_COUNTS="${1:-1 2 4}"
QUERIES="${2:-200}"
DATASET="${DATASET:-scifact}"
PYTHON="${PYTHON:-python3}"
[[ -x .venv/bin/python ]] && PYTHON=".venv/bin/python"

OUT_PSTATS="profiling/results/pstats"
OUT_TEXT="profiling/results/text"
mkdir -p "$OUT_PSTATS" "$OUT_TEXT"

# Single OpenMP thread during profiling: cProfile serialises Python-level frames
# anyway, and a fixed thread count keeps the attribution comparable between runs.
# KMP_DUPLICATE_LIB_OK works around the torch/faiss OpenMP clash on macOS.
export OMP_NUM_THREADS=1
export KMP_DUPLICATE_LIB_OK=TRUE
export TOKENIZERS_PARALLELISM=false

echo "Profiling configuration"
echo "  dataset      : $DATASET"
echo "  shard counts : $SHARD_COUNTS"
echo "  queries      : $QUERIES"
echo "  OMP threads  : $OMP_NUM_THREADS"
"$PYTHON" -c "import faiss,numpy,sys;print(f'  faiss {faiss.__version__}, numpy {numpy.__version__}, python {sys.version.split()[0]}')"

for S in $SHARD_COUNTS; do
  index_root="indexes/${DATASET}/s${S}"
  if [[ ! -d "$index_root" ]]; then
    echo "  [skip] S=$S — $index_root not built" >&2
    continue
  fi
  echo
  echo "== profiling S=$S =="
  "$PYTHON" -m cProfile -o "$OUT_PSTATS/s${S}.pstats" \
    scripts/run_bench.py \
      --index-base indexes --dataset "$DATASET" \
      --shards-list "$S" --queries "$QUERIES" \
      --merge-threads 4 --use-rerank \
      --out "profiling/results/bench_s${S}.jsonl" >/dev/null

  # Flat profile, ranked by self ("tottime") and by inclusive ("cumtime").
  "$PYTHON" - "$OUT_PSTATS/s${S}.pstats" "$OUT_TEXT/s${S}.flat.txt" <<'PY'
import pstats, sys
sys.path.insert(0, "profiling/scripts")
from pstats_paths import make_portable
stats = make_portable(pstats.Stats(sys.argv[1]))
with open(sys.argv[2], "w") as fh:
    stats.stream = fh
    fh.write("=== FLAT PROFILE — ranked by self time (tottime) ===\n")
    stats.sort_stats("tottime").print_stats(25)
    fh.write("\n\n=== CALL GRAPH — ranked by inclusive time (cumtime) ===\n")
    stats.sort_stats("cumtime").print_stats(25)
PY
  echo "  wrote $OUT_PSTATS/s${S}.pstats and $OUT_TEXT/s${S}.flat.txt"
done

echo
echo "Done. Next: bash profiling/scripts/generate_graph.sh"
