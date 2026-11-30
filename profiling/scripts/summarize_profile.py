"""summarize_profile.py — map cProfile hotspots onto the pipeline's four stages.

Emits profiling/results/hotspots.json (the record) and, when --latex is given,
paper/tables/profile_hotspots.tex. Attribution is by module path and function
name; anything that does not match a rule is reported as "other" rather than
being forced into a stage, so the residual is visible.

    python profiling/scripts/summarize_profile.py --latex
"""
from __future__ import annotations

import argparse
import json
import pstats
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
PSTATS_DIR = REPO_ROOT / "profiling" / "results" / "pstats"

# Ordered rules: first match wins. Keyed on (filename fragment, name fragment);
# an empty fragment matches anything. File fragments are matched against the whole
# path, so they name a directory or a package-qualified file: a bare "faiss" would
# also match this project's own src/sharded_faiss/ (the merge code would count as
# FAISS search), and a bare "encoder.py" would match the standard library's json.
STAGE_RULES = [
    ("Stage 4 (BM25 rerank)", [("bm25.py", ""), ("", "_tokenize")]),
    ("Stage 1 (encode)", [("torch", ""), ("tokenizers", ""), ("transformers", ""),
                          ("SentenceTransformer", ""), ("embed/encoder.py", ""),
                          ("", "encode"), ("", "TensorBase"), ("", "torch")]),
    ("Stage 2 (FAISS search)", [("/faiss/", ""), ("index/search.py", ""),
                                ("", "search_topk"), ("", "swigfaiss")]),
    ("Stage 3 (top-k merge)", [("topk.py", ""), ("heapq", ""), ("", "merge_topk")]),
    ("Evaluation only", [("", "recall_at_k")]),
    ("I/O and setup", [("json", ""), ("decoder.py", ""), ("io.py", ""),
                       ("storage.py", ""), ("", "read_jsonl"), ("npyio", "")]),
]


def _direct(filename: str, funcname: str) -> str:
    for stage, rules in STAGE_RULES:
        for file_frag, name_frag in rules:
            if (not file_frag or file_frag in filename) and (not name_frag or name_frag in funcname):
                return stage
    return "other"


def classify(filename: str, funcname: str, callers=None, stats=None) -> str:
    """Attribute a frame to a pipeline stage.

    Built-in frames (filename "~") carry no module path, so a name-based rule
    cannot place them: `re.findall` and `dict.get` are BM25 inner-loop calls,
    while `torch._C._nn.linear` belongs to the encoder. cProfile records each
    frame's callers, so an unmatched built-in inherits the stage of the caller
    that contributes the most calls. This keeps primitives with the stage that
    actually invoked them instead of pooling them into a meaningless residual.
    """
    stage = _direct(filename, funcname)
    if stage != "other" or not callers or stats is None:
        return stage

    tally: dict[str, int] = {}
    for (cfn, _cln, cname), cinfo in callers.items():
        parent = _direct(cfn, cname)
        if parent == "other":
            continue
        ncalls = cinfo[0] if isinstance(cinfo, tuple) else cinfo
        tally[parent] = tally.get(parent, 0) + ncalls
    return max(tally, key=tally.get) if tally else "other"


def summarize(path: Path) -> dict:
    st = pstats.Stats(str(path))
    total = st.total_tt
    by_stage: dict[str, float] = {}
    rows = []
    for (fn, ln, name), (_cc, nc, tt, ct, callers) in st.stats.items():
        stage = classify(fn, name, callers, st.stats)
        by_stage[stage] = by_stage.get(stage, 0.0) + tt
        rows.append({"function": name, "location": f"{Path(fn).name}:{ln}" if fn != "~" else "built-in",
                     "stage": stage, "self_s": round(tt, 4),
                     "self_pct": round(tt / total * 100, 2),
                     "cumulative_s": round(ct, 4), "calls": nc})
    rows.sort(key=lambda r: -r["self_s"])
    return {
        "total_self_time_s": round(total, 4),
        "by_stage_pct": {k: round(v / total * 100, 2)
                         for k, v in sorted(by_stage.items(), key=lambda kv: -kv[1])},
        "top_functions": rows[:15],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--latex", action="store_true", help="also write paper/tables/profile_hotspots.tex")
    args = ap.parse_args()

    out = {"_provenance": {
        "produced_by": "profiling/scripts/profile_pipeline.py then summarize_profile.py",
        "profiler": "cProfile (deterministic); gprof is inapplicable — see profiling/README.md",
        "note": "Startup, library import and Hugging Face network I/O are excluded from "
                "these profiles; profile_pipeline.py warms the model and pins offline mode "
                "before enabling the profiler.",
    }, "configurations": {}}

    for path in sorted(PSTATS_DIR.glob("pipeline_s*.pstats")):
        shards = int(path.stem.split("_s")[1])
        out["configurations"][f"S={shards}"] = summarize(path)

    dest = REPO_ROOT / "profiling" / "results" / "hotspots.json"
    dest.write_text(json.dumps(out, indent=2) + "\n")
    print(f"wrote {dest}")

    for cfg, data in out["configurations"].items():
        share = ", ".join(f"{k.split(' ')[0]}{k.split(' ')[1] if k.startswith('Stage') else ''}={v}%"
                          for k, v in list(data["by_stage_pct"].items())[:4])
        print(f"  {cfg}: total {data['total_self_time_s']}s | {share}")

    if args.latex:
        write_latex(out)


def write_latex(out: dict) -> None:
    """Per-stage share of self time at each shard count."""
    cfgs = list(out["configurations"])
    stages = ["Stage 1 (encode)", "Stage 2 (FAISS search)", "Stage 3 (top-k merge)",
              "Stage 4 (BM25 rerank)", "Evaluation only", "I/O and setup", "other"]
    lines = []
    for stage in stages:
        cells = " & ".join(f"{out['configurations'][c]['by_stage_pct'].get(stage, 0.0):.1f}\\%"
                           for c in cfgs)
        lines.append(f"{stage} & {cells} \\\\")
    header = " & ".join(f"$S={c.split('=')[1]}$" for c in cfgs)
    totals = " & ".join(f"{out['configurations'][c]['total_self_time_s']:.2f}\\,s" for c in cfgs)
    body = f"""\\begin{{table}}[t]
\\centering
\\footnotesize
\\begin{{tabular}}{{l{'c' * len(cfgs)}}}
\\toprule
Pipeline stage & {header} \\\\
\\midrule
{chr(10).join(lines)}
\\midrule
Total profiled self time & {totals} \\\\
\\bottomrule
\\end{{tabular}}
\\caption{{Share of profiled self time by pipeline stage, from deterministic
\\texttt{{cProfile}} runs of the standalone pipeline over 200 \\emph{{scifact}} queries.
Interpreter startup, library import and model-hub network I/O are excluded
(Section~\\ref{{sec:prof-method}}). Attribution is by module and function name;
frames matching no rule are reported as ``other'' rather than assigned to a stage.
Profiling inflates absolute runtime and these shares are of CPU self time, not of
wall-clock latency.}}
\\label{{tab:hotspots}}
\\end{{table}}
"""
    dest = REPO_ROOT / "paper" / "tables" / "profile_hotspots.tex"
    dest.write_text("% Generated by profiling/scripts/summarize_profile.py — do not edit by hand.\n"
                    "% Regenerate with: python profiling/scripts/summarize_profile.py --latex\n" + body)
    print(f"wrote {dest}")


if __name__ == "__main__":
    main()
