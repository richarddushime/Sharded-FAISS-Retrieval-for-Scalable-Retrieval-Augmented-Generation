#!/usr/bin/env bash
# generate_graph.sh — gprof2dot + Graphviz call graphs from the pipeline profiles.
#
#   bash profiling/scripts/generate_graph.sh [SHARD_COUNTS]
#
# Two renderings per configuration:
#   *_full.png  every node above 1% inclusive time — for inspection
#   *.pdf/.png  trimmed to 5% node / 3% edge — for report inclusion
#
# The trimmed view only raises the threshold; it never removes a node the full
# view shows as dominant, so no bottleneck is hidden by the filtering. Both .dot
# files are committed so the trimming can be checked; the full PNGs are not.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

SHARD_COUNTS="${1:-1 2 4}"
PYTHON="${PYTHON:-python3}"
[[ -x .venv/bin/python ]] && PYTHON=".venv/bin/python"
G2D="$(dirname "$PYTHON")/gprof2dot"
[[ -x "$G2D" ]] || G2D="gprof2dot"

command -v dot >/dev/null || { echo "graphviz 'dot' not found (brew install graphviz)" >&2; exit 1; }
mkdir -p profiling/results/dot profiling/figures

for S in $SHARD_COUNTS; do
  src="profiling/results/pstats/pipeline_s${S}.pstats"
  [[ -f "$src" ]] || { echo "  [skip] $src missing — run profile_pipeline.py first" >&2; continue; }

  "$G2D" -f pstats -n 1 -e 1 "$src" -o "profiling/results/dot/s${S}_full.dot" 2>/dev/null
  dot -Tpng -Gdpi=110 "profiling/results/dot/s${S}_full.dot" -o "profiling/figures/callgraph_s${S}_full.png"

  "$G2D" -f pstats -n 5 -e 3 "$src" -o "profiling/results/dot/s${S}.dot" 2>/dev/null
  dot -Tpdf "profiling/results/dot/s${S}.dot" -o "profiling/figures/callgraph_s${S}.pdf"
  dot -Tpng -Gdpi=110 "profiling/results/dot/s${S}.dot" -o "profiling/figures/callgraph_s${S}.png"

  nf=$(grep -cE '^\s+[0-9]+ \[' "profiling/results/dot/s${S}_full.dot")
  nt=$(grep -cE '^\s+[0-9]+ \[' "profiling/results/dot/s${S}.dot")
  echo "  S=$S: full $nf nodes, trimmed $nt nodes"
done

# The report includes the S=4 trimmed graph; copy it where LaTeX expects figures.
if [[ -f profiling/figures/callgraph_s4.pdf ]]; then
  cp profiling/figures/callgraph_s4.pdf paper/figures/callgraph_s4.pdf
  echo "  copied S=4 trimmed graph to paper/figures/"
fi
