#!/usr/bin/env bash
# reproduce_all.sh — one command from a clean checkout to the paper's numbers.
#
#   bash scripts/reproduce_all.sh smoke   # ~1 min, no network, no model download
#   bash scripts/reproduce_all.sh full    # downloads a BEIR corpus, embeds, benchmarks
#   bash scripts/reproduce_all.sh full trec-covid 1,2,4,8
#
# The smoke tier is what CI runs and what a reviewer should try first: it proves
# the correctness claims and the results/paper consistency without needing a
# network connection or an embedding model. The full tier reproduces the
# measured tables and figures and is inherently machine-dependent — absolute QPS
# will differ from the committed numbers; the trends are what reproduce.
set -euo pipefail

TIER="${1:-smoke}"
DATASET="${2:-scifact}"
SHARDS_LIST="${3:-1,2,4}"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-python3}"
# Prefer the project venv when present so a reviewer who ran `make setup` does
# not have to activate it by hand.
[[ -x .venv/bin/python ]] && PYTHON=".venv/bin/python"

CORPUS="data/${DATASET//-/_}.jsonl"
INDEX_BASE="indexes"
DATASET_KEY="${DATASET//-/_}"
RAW="results/raw"
PROCESSED="results/processed"

step() { printf '\n\033[1m▶ %s\033[0m\n' "$*"; }

step "Environment"
"$PYTHON" -V
"$PYTHON" -c "import faiss, numpy; print(f'faiss {faiss.__version__}, numpy {numpy.__version__}')"
mkdir -p "$RAW" "$PROCESSED"

# ── Tier 1: offline correctness ───────────────────────────────────────────
step "E01/E07 — correctness and rerank behaviour (offline unit tier)"
"$PYTHON" -m pytest -q

step "Results/paper consistency"
"$PYTHON" -m pytest -q tests/test_results_integrity.py

if [[ "$TIER" == "smoke" ]]; then
  step "Regenerating figures from committed results"
  "$PYTHON" paper/gen_assets.py
  echo
  echo "Smoke tier complete. Every correctness claim verified; figures rebuilt"
  echo "from results/raw/. Run '$0 full' to re-measure on this machine."
  exit 0
fi

if [[ "$TIER" != "full" ]]; then
  echo "Unknown tier '$TIER' (expected: smoke | full)" >&2
  exit 2
fi

# ── Tier 2: full measurement ──────────────────────────────────────────────
step "E02 setup — corpus"
if [[ -f "$CORPUS" ]]; then
  echo "reusing $CORPUS ($(wc -l < "$CORPUS") docs)"
else
  "$PYTHON" scripts/ingest_beir.py --dataset "$DATASET" --out "$CORPUS" \
    ${BEIR_MAX_DOCS:+--max-docs "$BEIR_MAX_DOCS" --shuffle}
fi

step "E02 setup — sharded indexes (S = $SHARDS_LIST)"
"$PYTHON" scripts/build_indexes_sweep.py \
  --input-jsonl "$CORPUS" \
  --index-base "$INDEX_BASE" \
  --dataset "$DATASET_KEY" \
  --shards-list "$SHARDS_LIST" \
  --index-kind ivf_flat

step "E02 — shard-count sweep"
"$PYTHON" scripts/run_bench.py \
  --index-base "$INDEX_BASE" \
  --dataset "$DATASET_KEY" \
  --shards-list "$SHARDS_LIST" \
  --merge-threads 4 \
  --use-rerank \
  --out "$RAW/${DATASET_KEY}_bench.jsonl"

MAX_SHARDS="${SHARDS_LIST##*,}"

step "E01 — real-corpus sharded-vs-exhaustive check (S = $MAX_SHARDS)"
"$PYTHON" scripts/check_shard_correctness.py \
  --index-root "$INDEX_BASE/$DATASET_KEY/s$MAX_SHARDS" \
  --shards "$MAX_SHARDS" --queries 25

step "E03 — task-parallel overlap, standalone"
"$PYTHON" scripts/run_bench_mpi.py \
  --index-root "$INDEX_BASE/$DATASET_KEY/s$MAX_SHARDS" \
  --shards "$MAX_SHARDS" --mpi-batch 16 --merge-threads 4 --use-rerank --omp-threads 4

step "E03 — task-parallel overlap, MPI ($((MAX_SHARDS + 1)) ranks)"
# --oversubscribe: S+1 ranks on a laptop normally exceeds the physical core count.
if command -v mpirun >/dev/null 2>&1; then
  mpirun --oversubscribe -np "$((MAX_SHARDS + 1))" "$PYTHON" scripts/run_bench_mpi.py \
    --index-root "$INDEX_BASE/$DATASET_KEY/s$MAX_SHARDS" \
    --shards "$MAX_SHARDS" --mpi-batch 16 --merge-threads 4 --use-rerank --omp-threads 4
else
  echo "mpirun not found — skipping the multi-rank run."
  echo "Install Open MPI, or use: docker compose run --rm mpi-sim $MAX_SHARDS"
fi

step "Figures"
"$PYTHON" paper/gen_assets.py

step "Verifying the regenerated results still fit"
"$PYTHON" -m pytest -q tests/test_results_integrity.py

cat <<SUMMARY

Full tier complete.
  measurements  $RAW/${DATASET_KEY}_bench.jsonl
  fitted law    $PROCESSED/${DATASET_KEY}_bench.fit.json
  figures       paper/figures/

E04 (WAN RTT sweep) needs Linux with root for tc/netem and is not run here;
see experiments/E04_wan_rtt.yaml.
SUMMARY
