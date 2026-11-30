# Profiling and Bottleneck Analysis

Deterministic call-graph profiling of the sharded retrieval pipeline, with
`gprof2dot` + Graphviz visualisations. Everything here regenerates from the
scripts in `profiling/scripts/`; the findings are in [summary.md](summary.md).

```bash
bash profiling/scripts/run_profile.sh "1 2 4" 200   # whole-script profile
python profiling/scripts/profile_pipeline.py --shards 4 --queries 200 \
    --out profiling/results/pstats/pipeline_s4.pstats
bash profiling/scripts/generate_graph.sh "1 2 4"    # gprof2dot -> Graphviz
python profiling/scripts/summarize_profile.py       # add --latex to rewrite the report's table
```

These overwrite the committed results; pass another `--out` to
`profile_pipeline.py` to profile without touching them.

## Why not gprof

The usual tool for a call-graph profile is `gprof` with `-pg`. It does not apply
here, for two reasons:

1. `gprof` instruments compiled binaries at build time via the compiler's `-pg`
   flag. This application is pure Python, so there is no object code of ours to
   instrument.
2. The one component that *is* native, FAISS, is consumed as a prebuilt wheel
   (`_swigfaiss.abi3.so`). Instrumenting it would require rebuilding FAISS from
   source with `-pg`, which would change the binary being measured.

The deterministic equivalent for this stack:

| gprof workflow | Used here | Why |
|---|---|---|
| `gcc -pg -g` build | none | no compiled sources exist |
| `gprof` flat profile | `cProfile` + `pstats` | deterministic, per-call, same flat/call-graph output |
| `gprof` call graph | `pstats` caller/callee records | equivalent inclusive/self decomposition |
| `gprof2dot` | **`gprof2dot -f pstats`** | the same tool; it reads pstats natively |
| Graphviz `dot` | Graphviz `dot` | unchanged |

## What the profiles exclude

A plain `cProfile` run over `scripts/run_bench.py` is dominated by things that
are not retrieval:

- **~38% `importlib`** — the interpreter loading torch, transformers and faiss.
- **~55% `_ssl._SSLSocket.read`** — Hugging Face hub revalidating the cached
  model over the network.

`profile_pipeline.py` therefore imports everything, warms the embedding model,
and pins `HF_HUB_OFFLINE=1` **before** enabling the profiler. Two profiles result:

- `pipeline_s*.pstats`: steady state, committed, and the source of every reported
  attribution;
- `s*.pstats`: the whole script, which shows the startup cost. At 2.8 MB each they
  are not committed; their flat listings in `results/text/` are.

File names in the committed profiles are machine-independent: `pstats_paths.py`
rewrites them as `site-packages/...`, `stdlib/...` or repository-relative paths
before a profile is saved or printed, leaving timings and call counts unchanged.

## Layout

```
profiling/
├── README.md                 this file
├── summary.md                findings, bottleneck classification, ranked opportunities
├── scripts/
│   ├── run_profile.sh        whole-script cProfile at S = 1, 2, 4
│   ├── profile_pipeline.py   steady-state profile, startup excluded
│   ├── generate_graph.sh     gprof2dot -> Graphviz, full + trimmed renderings
│   ├── summarize_profile.py  hotspot -> pipeline-stage attribution; emits LaTeX
│   └── pstats_paths.py       machine-independent file names in pstats output
├── results/
│   ├── pstats/               raw profiler output (binary)
│   ├── text/                 gprof-style flat + call-graph listings
│   ├── dot/                  gprof2dot output, trimmed (s*.dot) and full (s*_full.dot)
│   ├── bench_s*.jsonl        benchmark rows of the profiled whole-script runs
│   └── hotspots.json         per-stage shares, top functions, provenance
└── figures/
    ├── callgraph_s{1,2,4}.pdf/.png        trimmed (5% node, 3% edge) — report figure
    └── callgraph_s{1,2,4}_full.png        full (1% threshold), not committed
```

Both the trimmed and the full call graph are committed as `.dot`, so the
filtering can be checked: the trimmed view only raises the threshold and drops
no node that dominates the full view. The full PNGs regenerate from them,
e.g. `dot -Tpng profiling/results/dot/s4_full.dot -o profiling/figures/callgraph_s4_full.png`.

## Configuration profiled

BEIR `scifact` ($N = 5{,}183$), 200 queries, $k=10$, $M=50$, IVF-Flat shards with
`nprobe` 16, merge threads 4, BM25 reranking enabled, `OMP_NUM_THREADS=1`,
standalone (threads-only) pipeline at $S \in \{1,2,4\}$.

`OMP_NUM_THREADS=1` is pinned because `cProfile` observes Python frames only, so
FAISS's internal OpenMP threads are invisible to it either way, and one thread
keeps attribution comparable between configurations (see *Limitations* in
[summary.md](summary.md)).
