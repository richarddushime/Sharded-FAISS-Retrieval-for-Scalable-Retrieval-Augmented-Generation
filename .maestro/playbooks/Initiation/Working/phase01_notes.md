# Phase 01 notes — computed values and checks

Generated 2026-10-05 from `results/raw/` (unchanged; SHA-256 equal to `snapshot-before-phase01/raw/`).

## Values used in main.tex (script: `phase01_numbers.py` below)

```
## Time to solution (wall_median_s per pass)
ivf_flat: T(1)=0.341s  fastest 1x10 (openmp) T=0.142s  S=2.40  queries=3840
   best openmp: 1x10 p=10 T=0.142
   best mpi: 6x1 p=6 T=0.225
   best hybrid: 2x5 p=10 T=0.151
ivf_sq8: T(1)=1.506s  fastest 1x10 (openmp) T=0.285s  S=5.28  queries=3840
   best openmp: 1x10 p=10 T=0.285
   best mpi: 10x1 p=10 T=0.414
   best hybrid: 2x5 p=10 T=0.292
flat: T(1)=1.832s  fastest 1x8 (openmp) T=0.795s  S=2.30  queries=480
   best openmp: 1x8 p=8 T=0.795
   best mpi: 6x1 p=6 T=1.127
   best hybrid: 2x4 p=8 T=1.083
T1 ratio sq8/ivf_flat = 4.41
sq8 at p=4: [(1, 4, 0.437), (4, 1, 0.445), (2, 2, 0.444)] vs ivf_flat T(1) 0.341
fastest sq8 / fastest ivf_flat = 2.01

## Merge share of a pass (merge / sum of phases), rank 0
ivf_flat openmp 1x2:0.7% 1x3:0.8% 1x4:0.9% 1x5:1.0% 1x6:1.2% 1x8:1.2% 1x10:1.3%
ivf_flat mpi 2x1:1.1% 3x1:1.7% 4x1:2.1% 5x1:3.2% 6x1:4.2% 8x1:6.2% 10x1:7.6%
ivf_flat hybrid 2x2:1.3% 2x3:1.8% 2x4:1.9% 4x2:2.9% 2x5:2.0% 5x2:4.1%
ivf_sq8 openmp 1x2:0.2% 1x3:0.2% 1x4:0.3% 1x5:0.3% 1x6:0.3% 1x8:0.4% 1x10:0.5%
ivf_sq8 mpi 2x1:0.3% 3x1:0.6% 4x1:1.1% 5x1:1.3% 6x1:2.0% 8x1:3.7% 10x1:4.9%
ivf_sq8 hybrid 2x2:0.5% 2x3:0.6% 2x4:0.7% 4x2:1.4% 2x5:0.8% 5x2:2.1%
flat openmp 1x2:0.0% 1x3:0.0% 1x4:0.0% 1x5:0.0% 1x6:0.0% 1x8:0.0% 1x10:0.1%
flat mpi 2x1:0.0% 3x1:0.0% 4x1:0.0% 5x1:0.1% 6x1:0.2% 8x1:0.2% 10x1:0.3%
flat hybrid 2x2:0.1% 2x3:0.1% 2x4:0.1% 4x2:0.1% 2x5:0.1% 5x2:0.2%

## Scan per batch, pure MPI r=8 (rank 0), vs one-thread scan / 8
ivf_sq8: one-thread coarse 4.16 ms scan 42.78 ms per batch; ideal scan/8 5.35; measured r=8 scan 8.09 ms (1.51x ideal)
ivf_flat: one-thread coarse 4.12 ms scan 6.41 ms per batch; ideal scan/8 0.80; measured r=8 scan 3.80 ms (4.74x ideal)

## Exact Flat pure MPI vs bandwidth ratio
r=1: S=1.00  bw ratio=1.00  S/bw=1.00
r=2: S=1.06  bw ratio=1.14  S/bw=0.93
r=3: S=1.06  bw ratio=1.13  S/bw=0.93
r=4: S=1.07  bw ratio=1.14  S/bw=0.93
r=5: S=1.39  bw ratio=1.51  S/bw=0.92
r=6: S=1.63  bw ratio=1.70  S/bw=0.96
r=8: S=1.42  bw ratio=1.73  S/bw=0.82
r=10: S=1.51  bw ratio=1.41  S/bw=1.07

## Recall@10 by mode
ivf_flat {'sequential': [0.95206], 'openmp': [0.95206], 'mpi': [0.95031, 0.95034], 'hybrid': [0.95031, 0.95034]}
ivf_sq8 {'sequential': [0.9469], 'openmp': [0.9469], 'mpi': [0.94534, 0.94536], 'hybrid': [0.94534, 0.94536]}
flat {'sequential': [0.99979], 'openmp': [0.99979], 'mpi': [0.99708], 'hybrid': [0.99708]}

## Pipeline end-to-end (scifact S=4, 400 q)
{'standalone/sequential': '2.516s (n=3)', 'mpi/sequential': '2.791s (n=3)', 'standalone/pipelined': '2.384s (n=3)', 'mpi/pipelined': '2.889s (n=3)'}
standalone pipelined vs standalone sequential: 1.055
MPI pipelined vs MPI sequential: 0.966
MPI sequential vs standalone sequential (serving path under MPI): 0.902
MPI pipelined vs standalone sequential: 0.871
f_enc=0.892  bound 1/f_enc=1.121  per-stage ms {'encode': 5.587738124998509, 'search': 0.08646697750123167, 'fanout': 0.0, 'gather': 0.0, 'merge': 0.027613939992079395, 'rerank': 0.5645676449995563}
Amdahl with non-encoder speedup 2.4: 1.067
Amdahl with non-encoder speedup 5.28: 1.096
omp_threads recorded: [0]

## Repetitions
shard sweep reps per (corpus,S): {3}
bandwidth probe rows per ranks: {1}
transport runs_per_condition: 1
```

## Flat recall: tie check (in-process simulation over indexes/trec_covid/s1, 480 queries, non-BLAS kernels as in run_scaling.py)

```
recall r=1 0.99979  r=2 0.99708  r=4 0.99708
score lists identical r=1 vs r=2: True  r=1 vs r=4: True
queries whose id sets differ r=1 vs r=2: 13
every differing id has the k-th (boundary) score: True
r=1 query 115: k-th score 0.6521875; GT-only ids [(126830, 0.6521874666213989)]; returned-only [(117861, 0.6521875262260437)]
```

Reading: recall 0.99979 (r=1) and 0.99708 (r=2, r=4) are reproduced exactly; score lists are identical at every r;
the 13 queries whose identifier sets differ differ only among documents carrying the k-th score (ties).
The single r=1 miss is a near-tie (6e-8 apart) ordered differently by the BLAS-path ground truth and the non-BLAS search.
IVF recall also differs between r=1 (0.952 / 0.947) and r>1 (0.950 / 0.945); the report already attributed this to the
same duplicate-abstract ties (in-process r=1 vs r=4 check, Section VIII).

## Code facts behind the parallelism-levels table

- `scripts/run_pipeline_speedup.sh:22` exports `OMP_NUM_THREADS=1` to every process; all rows record `omp_threads: 0` (no override).
- `scripts/run_bench_mpi.py:249-264`: standalone `search()` loops over shards in a list comprehension; the ThreadPoolExecutor runs only when `--timeout-s > 0`.
- `scripts/run_scaling.py` runs ranks x threads with no pipeline (`one_pass()`); launched by `run_scaling_sweep.sh`.
- `scripts/run_shard_sweep_repeated.sh:22` exports `OMP_NUM_THREADS=1`; `scripts/run_bench.py:133` searches shards in turn.
- `scripts/probe_bandwidth.py:28` sets `faiss.omp_set_num_threads(1)` per rank.
- Transport comparison (`results/raw/transport_comparison.json` _provenance): OMP_NUM_THREADS=2 in both conditions; `run_multinode.sh` passes `--omp-threads 2`;
  `overlap_savings_ms` > 0 (517.4, 419.3) shows the pipelined coordinator. It is therefore the one measured run with all three levels (Linux containers).
  This contradicts the playbook's expected sentence 'no measured experiment runs all three levels'; the report states the measured fact instead.

## Phase-01 instruction corrections applied while executing

- 0.97x is MPI pipelined vs MPI sequential; MPI pipelined vs standalone sequential is 0.87x (both stated).
- 'Limit identical claim to IVF, where recall is the same at every p' is contradicted by the data; the claim was limited to scores instead.
- Bandwidth wording also fixed in the abstract (line 40), not only in the Conclusion.

## phase01_numbers.py

```python
import json, statistics as st
R="results/raw/"
L=lambda f:[json.loads(l) for l in open(R+f) if l.strip()]
S={k:L(f"scaling_{k}.jsonl") for k in ("ivf_flat","ivf_sq8","flat")}
print("## Time to solution (wall_median_s per pass)")
for k,rs in S.items():
    t1=next(r for r in rs if r["p"]==1)["wall_median_s"]; b=min(rs,key=lambda r:r["wall_median_s"])
    print(f"{k}: T(1)={t1:.3f}s  fastest {b['ranks']}x{b['threads']} ({b['mode']}) T={b['wall_median_s']:.3f}s  S={t1/b['wall_median_s']:.2f}  queries={rs[0]['queries']}")
    for mode in ("openmp","mpi","hybrid"):
        m=min((r for r in rs if r["mode"]==mode),key=lambda r:r["wall_median_s"])
        print(f"   best {mode}: {m['ranks']}x{m['threads']} p={m['p']} T={m['wall_median_s']:.3f}")
f1=next(r for r in S["ivf_flat"] if r["p"]==1)["wall_median_s"]; q1=next(r for r in S["ivf_sq8"] if r["p"]==1)["wall_median_s"]
print(f"T1 ratio sq8/ivf_flat = {q1/f1:.2f}")
print("sq8 at p=4:", [(r["ranks"],r["threads"],round(r["wall_median_s"],3)) for r in S["ivf_sq8"] if r["p"]==4], f"vs ivf_flat T(1) {f1:.3f}")
bf=min(r["wall_median_s"] for r in S["ivf_flat"]); bq=min(r["wall_median_s"] for r in S["ivf_sq8"])
print(f"fastest sq8 / fastest ivf_flat = {bq/bf:.2f}")
print("\n## Merge share of a pass (merge / sum of phases), rank 0")
for k,rs in S.items():
    for mode in ("openmp","mpi","hybrid"):
        v=[(r["ranks"],r["threads"],100*r["phases_median_pass_s"]["merge"]/sum(r["phases_median_pass_s"].values())) for r in sorted(rs,key=lambda r:r["p"]) if r["mode"]==mode]
        print(k,mode," ".join(f"{a}x{b}:{c:.1f}%" for a,b,c in v))
print("\n## Scan per batch, pure MPI r=8 (rank 0), vs one-thread scan / 8")
for k in ("ivf_sq8","ivf_flat"):
    r1=next(r for r in S[k] if r["p"]==1); r8=next(r for r in S[k] if r["ranks"]==8 and r["threads"]==1)
    nb=r8["queries"]/r8["batch"]; s1=r1["phases_median_pass_s"]["scan"]/nb*1e3; c1=r1["phases_median_pass_s"]["coarse"]/nb*1e3
    s8=r8["phases_median_pass_s"]["scan"]/nb*1e3
    print(f"{k}: one-thread coarse {c1:.2f} ms scan {s1:.2f} ms per batch; ideal scan/8 {s1/8:.2f}; measured r=8 scan {s8:.2f} ms ({s8/(s1/8):.2f}x ideal)")
print("\n## Exact Flat pure MPI vs bandwidth ratio")
bw=L("bandwidth_probe.jsonl"); b1=bw[0]["aggregate_gb_s"]; t1=next(r for r in S["flat"] if r["p"]==1)["wall_median_s"]
for b in bw:
    r=[x for x in S["flat"] if x["ranks"]==b["ranks"] and x["threads"]==1]
    if r: print(f"r={b['ranks']}: S={t1/r[0]['wall_median_s']:.2f}  bw ratio={b['aggregate_gb_s']/b1:.2f}  S/bw={t1/r[0]['wall_median_s']/(b['aggregate_gb_s']/b1):.2f}")
print("\n## Recall@10 by mode")
for k,rs in S.items():
    print(k, {m: sorted({round(r['recall_at_k'],5) for r in rs if r['mode']==m}) for m in ('sequential','openmp','mpi','hybrid')})
print("\n## Pipeline end-to-end (scifact S=4, 400 q)")
P=L("pipeline_speedup.jsonl"); w={}
for r in P: w.setdefault((r["mode"],r["schedule"]),[]).append(r["wall_s"])
m={k:st.median(v) for k,v in w.items()}
print({f"{a}/{b}":f"{x:.3f}s (n={len(w[(a,b)])})" for (a,b),x in m.items()})
print(f"standalone pipelined vs standalone sequential: {m[('standalone','sequential')]/m[('standalone','pipelined')]:.3f}")
print(f"MPI pipelined vs MPI sequential: {m[('mpi','sequential')]/m[('mpi','pipelined')]:.3f}")
print(f"MPI sequential vs standalone sequential (serving path under MPI): {m[('standalone','sequential')]/m[('mpi','sequential')]:.3f}")
print(f"MPI pipelined vs standalone sequential: {m[('standalone','sequential')]/m[('mpi','pipelined')]:.3f}")
seq=[r for r in P if r["mode"]=="standalone" and r["schedule"]=="sequential"]
st_ = ("encode","search","fanout","gather","merge","rerank")
per={s:st.median(r[f"{s}_ms_avg"] for r in seq) for s in st_}; f=per["encode"]/sum(per.values())
print(f"f_enc={f:.3f}  bound 1/f_enc={1/f:.3f}  per-stage ms {per}")
for s in (2.40,5.28): print(f"Amdahl with non-encoder speedup {s}: {1/(f+(1-f)/s):.3f}")
print("omp_threads recorded:", sorted({r['omp_threads'] for r in P}))
print("\n## Repetitions")
SW=L("shard_sweep_repeated.jsonl"); from collections import Counter
print("shard sweep reps per (corpus,S):", set(Counter((r['corpus'],r['shards']) for r in SW).values()))
print("bandwidth probe rows per ranks:", set(Counter(b['ranks'] for b in bw).values()))
print("transport runs_per_condition:", json.load(open(R+"transport_comparison.json"))["_provenance"]["runs_per_condition"])
```
