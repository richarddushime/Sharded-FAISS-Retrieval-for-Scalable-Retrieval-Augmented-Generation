#!/usr/bin/env bash
# Repeated shard sweep of the serving driver on both corpora, alternating the order
# of shard counts between repetitions so that no configuration always runs first.
#
#   bash scripts/run_shard_sweep_repeated.sh [reps] [out.jsonl]
#
# BM25 reranking is off: its cost does not depend on S, and on trec-covid its
# coordinator-side index over all 171k documents is the largest memory consumer.
set -euo pipefail
cd "$(dirname "$0")/.."

REPS="${1:-3}"
OUT="${2:-results/raw/shard_sweep_repeated.jsonl}"
PY="${PY:-.venv/bin/python}"
# Each run starts a fresh result file so repeated runs cannot duplicate rows;
# APPEND=1 adds to an existing file instead (e.g. to fill in missing configurations).
mkdir -p "$(dirname "$OUT")"
[[ "${APPEND:-0}" == 1 ]] || : > "$OUT"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

export KMP_DUPLICATE_LIB_OK=TRUE OMP_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

for rep in $(seq 1 "$REPS"); do
  if (( rep % 2 )); then order="1,2,4"; else order="4,2,1"; fi
  for corpus in scifact trec_covid; do
    part="$TMP/${corpus}_${rep}.jsonl"
    "$PY" scripts/run_bench.py --dataset "$corpus" --shards-list "$order" --out "$part" \
      | grep -A4 "^Shards"
    "$PY" - "$part" "$corpus" "$rep" "$order" "$OUT" <<'EOF'
import json, sys
part, corpus, rep, order, out = sys.argv[1:]
with open(out, "a", encoding="utf-8") as f:
    for line in open(part, encoding="utf-8"):
        row = json.loads(line)
        row.update(corpus=corpus, rep=int(rep), shard_order=order)
        f.write(json.dumps(row) + "\n")
EOF
  done
done
