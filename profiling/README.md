# Profiling and Bottleneck Analysis

Deterministic call-graph profiling of the sharded retrieval pipeline, with
`gprof2dot` + Graphviz visualisations. Everything here regenerates from the
scripts in `scripts/`.

```bash
bash profiling/scripts/run_profile.sh "1 2 4" 200   # whole-script profile
python profiling/scripts/profile_pipeline.py --shards 4 --queries 200 \
    --out profiling/results/pstats/pipeline_s4.pstats
bash profiling/scripts/generate_graph.sh "1 2 4"    # gprof2dot -> Graphviz
python profiling/scripts/summarize_profile.py --latex
```

## Why not gprof

The profiling plan specifies `gprof` with `-pg`. **`gprof` is not applicable to
this project**, for two independent reasons:

1. `gprof` instruments compiled binaries at build time via the compiler's `-pg`
   flag. This application contains **zero compiled sources** — it is 29 Python
   modules. There is no object code of ours to instrument.
2. The one component that *is* native, FAISS, is consumed as a prebuilt wheel
   (`_swigfaiss.abi3.so`). Instrumenting it would require rebuilding FAISS from
   source with `-pg`, which would change the binary being measured.

Rather than fabricate a `gprof` run, we use the deterministic equivalent for
this stack:

| Plan calls for | Used here | Why |
|---|---|---|
| `gcc -pg -g` build | none | no compiled sources exist |
| `gprof` flat profile | `cProfile` + `pstats` | deterministic, per-call, same flat/call-graph output |
| `gprof` call graph | `pstats` caller/callee records | equivalent inclusive/self decomposition |
| `gprof2dot` | **`gprof2dot -f pstats`** | the same tool; it reads pstats natively |
| Graphviz `dot` | Graphviz `dot` | unchanged |

`gprof2dot` and Graphviz — the visualisation half of the plan — are used exactly
as specified.

## What the profiles exclude, and why it matters

A naive `cProfile` run over `scripts/run_bench.py` is dominated by things that
are not retrieval:

- **~38% `importlib`** — the interpreter loading torch, transformers and faiss.
- **~55% `_ssl._SSLSocket.read`** — Hugging Face hub revalidating the cached
  model over the network.

Reporting either as a pipeline hotspot would repeat exactly the class of
measurement error the project documents elsewhere. `profile_pipeline.py`
therefore imports everything, warms the embedding model, and pins
`HF_HUB_OFFLINE=1` **before** enabling the profiler. Both profiles are kept:
`s*.pstats` (whole script, shows startup cost) and `pipeline_s*.pstats` (steady
state, used for all reported attribution).

## Layout

```
profiling/
├── README.md                 this file
├── summary.md                findings, bottleneck classification, ranked opportunities
├── scripts/
│   ├── run_profile.sh        whole-script cProfile at S = 1, 2, 4
│   ├── profile_pipeline.py   steady-state profile, startup excluded
│   ├── generate_graph.sh     gprof2dot -> Graphviz, full + trimmed renderings
│   └── summarize_profile.py  hotspot -> pipeline-stage attribution; emits LaTeX
├── results/
│   ├── pstats/               raw profiler output (binary)
│   ├── text/                 gprof-style flat + call-graph listings
│   ├── dot/                  gprof2dot output
│   └── hotspots.json         per-stage shares, top functions, provenance
└── figures/
    ├── callgraph_s{1,2,4}.pdf/.png        trimmed (5% node, 3% edge) — report figure
    └── callgraph_s{1,2,4}_full.png        full (1% threshold) — for inspection
```

Both trimmed and full graphs are committed so the filtering can be audited: the
trimmed view only raises the threshold and never drops a node the full view
shows as dominant.

## Configuration profiled

BEIR `scifact` ($N = 5{,}183$), 200 queries, $k=10$, $M=50$, IVF-Flat shards with
`nprobe` 16, merge threads 4, BM25 reranking enabled, `OMP_NUM_THREADS=1`,
standalone (threads-only) pipeline at $S \in \{1,2,4\}$.

`OMP_NUM_THREADS=1` is pinned deliberately: `cProfile` observes Python frames
only, so FAISS's internal OpenMP threads are invisible to it either way, and
pinning keeps attribution comparable between configurations. This is a stated
limitation, not an oversight — see `summary.md`.
