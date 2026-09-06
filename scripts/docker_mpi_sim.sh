#!/usr/bin/env bash
set -euo pipefail

# One-container MPI simulation: 1 coordinator rank + S shard ranks.
# Usage (inside container): docker_mpi_sim.sh [SHARDS] [extra args to run_bench_mpi.py]
# Example: ./scripts/docker_mpi_sim.sh 4 --queries 100
#
# Corpus (env vars):
#   BEIR_DATASET=trec-covid (default) — ~171k docs, clears this project's
#     N>=100k scaling target. First run downloads + embeds the full corpus,
#     which takes a while on CPU (~171k docs to embed); cached under
#     ${DATA_DIR} after.
#   BEIR_DATASET=scifact — offline-friendly backup: ~5k docs, downloads and
#     embeds in well under a minute, useful when trec-covid's size/download
#     time is impractical (e.g. CI, low-bandwidth links).
#   BEIR_MAX_DOCS — optional cap passed through to scripts/ingest_beir.py
#     --max-docs, to shrink BEIR_DATASET without switching datasets.
# Any other BEIR dataset name also works (see: python scripts/ingest_beir.py --list).

SHARDS="${1:-4}"
if [[ "${#}" -ge 1 ]]; then
  shift
fi

ROOT="${ROOT:-/app}"
DATA_DIR="${DATA_DIR:-${ROOT}/data}"
BEIR_DATASET="${BEIR_DATASET:-trec-covid}"
BEIR_MAX_DOCS="${BEIR_MAX_DOCS:-}"

export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"

mkdir -p "${DATA_DIR}"

CORPUS_JSONL="${DATA_DIR}/${BEIR_DATASET}.jsonl"
if [[ ! -s "${CORPUS_JSONL}" ]]; then
  INGEST_ARGS=(--dataset "${BEIR_DATASET}" --out "${CORPUS_JSONL}" --raw-dir "${DATA_DIR}/beir_raw")
  if [[ -n "${BEIR_MAX_DOCS}" ]]; then
    INGEST_ARGS+=(--max-docs "${BEIR_MAX_DOCS}")
  fi
  python "${ROOT}/scripts/ingest_beir.py" "${INGEST_ARGS[@]}"
fi

INDEX_ROOT="${INDEX_ROOT:-${ROOT}/indexes/${BEIR_DATASET}/s${SHARDS}}"
mkdir -p "${INDEX_ROOT}"

if [[ ! -f "${INDEX_ROOT}/shard_0000/faiss.index" ]]; then
  python "${ROOT}/scripts/build_index.py" \
    --input-jsonl "${CORPUS_JSONL}" \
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
