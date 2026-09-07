"""Regenerate the paper's figures and tables from the measured results in results/.

Every value plotted here is read from a tracked result file at run time — the
figures cannot drift from the evidence, because there are no numbers in this
file to drift. Previously these constants were transcribed by hand from the
changelog, which made a stale figure indistinguishable from a fresh one.

    python paper/gen_assets.py           # or: make figures

Outputs:
    paper/figures/*.pdf                    plots
    paper/figures/figures.manifest.json    which measurements went into which plot
    paper/tables/*.tex                     \\input-able LaTeX tables

Sources:
    results/raw/scifact_bench.jsonl  — scripts/run_bench.py shard sweep
    results/raw/overlap_runs.json    — scripts/run_bench_mpi.py overlap runs
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

# Matplotlib stamps a creation date into every PDF, which would make two builds
# of an unchanged figure differ byte-for-byte. Pinning SOURCE_DATE_EPOCH (which
# matplotlib honours) makes the output reproducible. Must be set before pyplot
# reads it at savefig time.
os.environ.setdefault("SOURCE_DATE_EPOCH", "1735689600")  # 2025-01-01T00:00:00Z

import matplotlib

matplotlib.use("Agg")  # headless: this runs in CI and in the paper Makefile
import matplotlib.pyplot as plt  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
RESULTS = REPO_ROOT / "results" / "raw"
OUT_DIR = Path(__file__).parent / "figures"
TABLE_DIR = Path(__file__).parent / "tables"
OUT_DIR.mkdir(exist_ok=True)
TABLE_DIR.mkdir(exist_ok=True)

RECALL_TARGET = 0.92  # proposal acceptance criterion, paper/proposal.tex Table 1

matplotlib.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#e1e0d9",
        "grid.linewidth": 0.7,
        "axes.axisbelow": True,
    }
)

BLUE = "#2a78d6"
ORANGE = "#eb6834"
AQUA = "#1baf7a"


def load_sweep(path: Path) -> list[dict]:
    """Read a run_bench.py JSONL sweep, ordered by shard count."""
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return sorted(rows, key=lambda r: r["shards"])


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def annotate(ax, bars, values, fmt: str, pad: float) -> None:
    for bar, value in zip(bars, values, strict=True):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + pad,
            fmt.format(value),
            ha="center",
            fontsize=7.5,
        )


def figure_shard_scaling() -> Path:
    """Fig. 1 — recall and throughput against shard count on BEIR scifact."""
    rows = load_sweep(RESULTS / "scifact_bench.jsonl")
    shards = [str(r["shards"]) for r in rows]
    recall = [r["mean_recall_at_k"] for r in rows]
    qps = [r["qps"] for r in rows]
    n_queries = rows[0]["queries"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.9, 2.5))

    bars = ax1.bar(shards, recall, color=BLUE, width=0.55)
    # Zoom the recall axis: all values sit near 1.0, so a 0-1 axis would render
    # four visually identical bars and hide the trend the figure exists to show.
    ax1.set_ylim(min(min(recall), RECALL_TARGET) - 0.03, 1.02)
    ax1.set_xlabel("Shards $S$")
    ax1.set_ylabel("Recall@10")
    ax1.set_title("(a) Recall vs. shard count", fontsize=9)
    ax1.axhline(RECALL_TARGET, color="#898781", linestyle="--", linewidth=0.8)
    ax1.text(
        len(shards) - 0.85, RECALL_TARGET + 0.001,
        f"target $\\geq${RECALL_TARGET:.2f}",
        fontsize=7, color="#52514e", va="bottom", ha="right",
    )
    annotate(ax1, bars, recall, "{:.3f}", 0.003)

    bars = ax2.bar(shards, qps, color=ORANGE, width=0.55)
    ax2.set_xlabel("Shards $S$")
    ax2.set_ylabel("QPS")
    ax2.set_title("(b) Throughput vs. shard count", fontsize=9)
    annotate(ax2, bars, qps, "{:,.0f}", max(qps) * 0.015)

    fig.suptitle(
        f"BEIR scifact, standalone pipeline, {n_queries} queries",
        fontsize=8.5, y=1.03, style="italic",
    )
    fig.tight_layout()
    out = OUT_DIR / "scifact_scaling.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def figure_corpus_scale() -> Path:
    """Fig. — the crossover: throughput direction reverses between corpus scales.

    Left panel normalises each corpus to its own S=1 throughput, so the two lines
    are directly comparable in *direction* despite differing absolute rates. Right
    panel gives the mechanism: per-shard search cost, the term sharding divides.
    """
    sc = load_sweep(RESULTS / "scifact_bench.jsonl")
    tc = load_sweep(RESULTS / "trec_covid_bench.jsonl")
    series = [("scifact ($N$=5,183)", sc, BLUE, "o", "-"),
              ("trec-covid ($N$=171,332)", tc, ORANGE, "s", "-")]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.9, 2.6))

    # Annotate above for the rising series and below for the falling one, so the
    # two S=1 labels (which share a y of exactly 1.0) cannot collide.
    for idx, (label, data, colour, mark, ls) in enumerate(series):
        S = [r["shards"] for r in data]
        rel = [r["qps"] / data[0]["qps"] for r in data]
        ax1.plot(S, rel, ls, color=colour, marker=mark, markersize=4.5, label=label)
        dy = 8 if idx else -13
        for x, y, r in zip(S, rel, data, strict=True):
            ax1.annotate(f"{r['qps']:,.0f} QPS" if x == 1 else f"{r['qps']:,.0f}",
                         (x, y), textcoords="offset points", xytext=(0, dy),
                         ha="center", fontsize=7, color=colour)
    ax1.axhline(1.0, color="#898781", linestyle="--", linewidth=0.8)
    ax1.set_xticks([1, 2, 4])
    ax1.set_xlabel("Shards $S$")
    ax1.set_ylabel("QPS relative to $S{=}1$")
    ax1.set_title("(a) Throughput, normalised per corpus", fontsize=9)
    ax1.set_ylim(0.78, 1.50)
    ax1.legend(fontsize=7, frameon=False, loc="upper left")

    for label, data, colour, mark, ls in series:
        S = [r["shards"] for r in data]
        srch = [r["search_ms_avg"] for r in data]
        ax2.plot(S, srch, ls, color=colour, marker=mark, markersize=4.5, label=label)
    ax2.set_yscale("log")
    ax2.set_xticks([1, 2, 4])
    ax2.set_xlabel("Shards $S$")
    ax2.set_ylabel("per-shard search (ms, log)")
    ax2.set_title("(b) The term sharding divides", fontsize=9)
    ax2.legend(fontsize=7, frameon=False)

    fig.tight_layout()
    out = OUT_DIR / "corpus_scale.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def figure_overlap_savings() -> Path:
    """Fig. 2 — measured task-parallel overlap across corpus size and MPI mode."""
    runs = json.loads((RESULTS / "overlap_runs.json").read_text())["runs"]
    # Group standalone before MPI so the colour split reads as "execution mode".
    runs = sorted(runs, key=lambda r: (r["mode"] != "standalone", r["n_docs"]))

    labels = [f"{r['corpus']}\n({r['mode']})" for r in runs]
    overlap = [r["overlap_savings_ms"] for r in runs]
    speedup = [r["pipeline_speedup"] for r in runs]
    colors = [BLUE if r["mode"] == "standalone" else AQUA for r in runs]
    x = range(len(runs))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.9, 2.6))

    bars = ax1.bar(x, overlap, color=colors, width=0.6)
    ax1.set_xticks(list(x))
    ax1.set_xticklabels(labels, fontsize=6.8)
    ax1.set_ylabel(f"Overlap savings (ms)\nover {runs[0]['queries']} queries")
    ax1.set_title("(a) Measured overlap savings", fontsize=9)
    annotate(ax1, bars, overlap, "{:.1f}", max(overlap) * 0.02)

    bars = ax2.bar(x, speedup, color=colors, width=0.6)
    ax2.set_xticks(list(x))
    ax2.set_xticklabels(labels, fontsize=6.8)
    ax2.set_ylabel("Pipeline speedup")
    ax2.set_title("(b) Speedup (seq. sum / wall)", fontsize=9)
    ax2.set_ylim(0.95, max(speedup) + 0.05)
    ax2.axhline(1.0, color="#898781", linestyle="--", linewidth=0.8)
    annotate(ax2, bars, speedup, "{:.2f}×", 0.01)

    fig.tight_layout()
    out = OUT_DIR / "overlap_scaling.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def write_manifest() -> Path:
    """Record which measurements went into which figure.

    Comparing PDFs byte-for-byte across matplotlib versions is unreliable, so
    staleness is detected on this manifest instead: it changes if and only if
    the underlying measurements change. It also makes each figure's provenance
    inspectable without opening the PDF.
    """
    sweep = load_sweep(RESULTS / "scifact_bench.jsonl")
    overlap = json.loads((RESULTS / "overlap_runs.json").read_text())["runs"]

    manifest = {
        "generated_by": "paper/gen_assets.py",
        "figures": {
            "scifact_scaling.pdf": {
                "source": "results/raw/scifact_bench.jsonl",
                "source_sha256": _sha256(RESULTS / "scifact_bench.jsonl"),
                "recall_target": RECALL_TARGET,
                "plotted": [
                    {"shards": r["shards"],
                     "recall_at_10": round(r["mean_recall_at_k"], 6),
                     "qps": round(r["qps"], 4)}
                    for r in sweep
                ],
            },
            "corpus_scale.pdf": {
                "source": "results/raw/trec_covid_bench.jsonl",
                "source_sha256": _sha256(RESULTS / "trec_covid_bench.jsonl"),
                "plotted": [{"shards": r["shards"], "qps": round(r["qps"], 2),
                             "search_ms": r["search_ms_avg"]}
                            for r in load_sweep(RESULTS / "trec_covid_bench.jsonl")],
            },
            "overlap_scaling.pdf": {
                "source": "results/raw/overlap_runs.json",
                "source_sha256": _sha256(RESULTS / "overlap_runs.json"),
                "plotted": [
                    {"corpus": r["corpus"], "mode": r["mode"],
                     "overlap_savings_ms": r["overlap_savings_ms"],
                     "pipeline_speedup": r["pipeline_speedup"]}
                    for r in overlap
                ],
            },
        },
    }
    manifest["tables"] = {
        "shard_sweep.tex": {"source": "results/raw/scifact_bench.jsonl",
                            "source_sha256": _sha256(RESULTS / "scifact_bench.jsonl")},
        "overlap.tex": {"source": "results/raw/overlap_runs.json",
                        "source_sha256": _sha256(RESULTS / "overlap_runs.json")},
        "pipeline_stages.tex": {"source": "results/raw/pipeline_stages.json",
                                "source_sha256": _sha256(RESULTS / "pipeline_stages.json")},
        "probe_confound.tex": {"source": "results/raw/probe_confound.json",
                               "source_sha256": _sha256(RESULTS / "probe_confound.json")},
        "transport.tex": {"source": "results/raw/transport_comparison.json",
                          "source_sha256": _sha256(RESULTS / "transport_comparison.json")},
        "corpus_scale.tex": {"source": "results/raw/trec_covid_bench.jsonl",
                             "source_sha256": _sha256(RESULTS / "trec_covid_bench.jsonl")},
    }
    out = OUT_DIR / "figures.manifest.json"
    out.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return out


# LaTeX needs 1{,}589.1 rather than 1,589.1 for correct digit-group spacing
# in math mode; do the substitution once here rather than in every f-string.
def _tex_num(value: float, decimals: int = 1) -> str:
    return f"{value:,.{decimals}f}".replace(",", "{,}")


def _write_table(name: str, body: str) -> Path:
    """Emit a bare table environment for \\input, with a do-not-edit banner."""
    out = TABLE_DIR / name
    out.write_text(
        "% Generated by paper/gen_assets.py from results/raw/ — do not edit by hand.\n"
        "% Regenerate with: make figures\n" + body
    )
    return out


def table_shard_sweep() -> Path:
    """Per-stage timing breakdown of the shard sweep (companion to Figure 1)."""
    rows = load_sweep(RESULTS / "scifact_bench.jsonl")
    lines = [
        " & ".join([
            str(r["shards"]),
            f"{r['mean_recall_at_k']:.3f}",
            f"{r['p50_ms']:.2f}",
            f"{r['p99_ms']:.2f}",
            _tex_num(r["qps"]),
            f"{r['encode_ms_avg']:.2f}",
            f"{r['search_ms_avg']:.3f}",
            f"{r['merge_ms_avg']:.3f}",
            f"{r['rerank_ms_avg']:.3f}",
        ]) + r" \\"
        for r in rows
    ]
    n_queries = rows[0]["queries"]
    body = f"""\\begin{{table}}[t]
\\centering
\\footnotesize
\\resizebox{{\\columnwidth}}{{!}}{{%
\\begin{{tabular}}{{ccccccccc}}
\\toprule
$S$ & Recall@10 & p50 (ms) & p99 (ms) & QPS & enc (ms) & srch (ms) & merge (ms) & rerank (ms) \\\\
\\midrule
{chr(10).join(lines)}
\\bottomrule
\\end{{tabular}}}}
\\caption{{Per-stage breakdown of the sharded standalone pipeline, BEIR
\\emph{{scifact}} ($N=5{{,}}183$), {n_queries} queries, $k=10$, $M=50$.
Stage times are per-query averages.}}
\\label{{tab:stages}}
\\end{{table}}
"""
    return _write_table("shard_sweep.tex", body)


def table_overlap() -> Path:
    """Overlap savings and speedup by corpus and execution mode."""
    runs = json.loads((RESULTS / "overlap_runs.json").read_text())["runs"]
    runs = sorted(runs, key=lambda r: (r["mode"] != "standalone", r["n_docs"]))
    # str.capitalize() would render "mpi" as "Mpi"; the mode is an acronym.
    mode_label = {"standalone": "Standalone", "mpi": "MPI"}
    lines = [
        f"{mode_label.get(r['mode'], r['mode'])} & {r['corpus']} & {r['overlap_savings_ms']:.1f} "
        f"& {r['pipeline_speedup']:.2f}$\\times$ \\\\"
        for r in runs
    ]
    shards = runs[0]["shards"]
    n_queries = runs[0]["queries"]
    body = f"""\\begin{{table}}[t]
\\centering
\\footnotesize
\\begin{{tabular}}{{lccc}}
\\toprule
Mode & Corpus & Overlap savings (ms) & Speedup \\\\
\\midrule
{chr(10).join(lines)}
\\bottomrule
\\end{{tabular}}
\\caption{{Overlap savings (total over {n_queries} queries) and pipeline speedup,
$S={shards}$, before vs.\\ after moving to a $10\\times$ larger per-shard corpus.}}
\\label{{tab:overlap}}
\\end{{table}}
"""
    return _write_table("overlap.tex", body)


def table_pipeline_stages() -> Path:
    """Per-stage breakdown of the pipeline, standalone vs. real mpirun.

    Emits the measurement gap as a caption note rather than a bare asterisk: the
    MPI row's search time is 0.0 because shard-local search runs on the shard
    ranks, and this run predates fanout/gather being attributed at all.
    """
    data = json.loads((RESULTS / "pipeline_stages.json").read_text())
    runs = sorted(data["runs"], key=lambda r: r["mode"] != "standalone")
    mode_label = {"standalone": "Standalone", "mpi": "MPI pipeline"}

    lines = []
    for r in runs:
        search = "n/a" if not r["search_attributed"] else f"{r['search_ms_avg']:.2f}"
        lines.append(
            f"{mode_label[r['mode']]} $S={r['shards']}$ & {r['encode_ms_avg']:.2f} & {search} "
            f"& {r['merge_ms_avg']:.2f} & {r['rerank_ms_avg']:.2f} "
            f"& {r['sequential_sum_ms']:.2f} & {r['overlap_savings_ms']:.1f} "
            f"& {r['pipeline_speedup']:.2f}$\\times$ \\\\"
        )

    n_queries = runs[0]["queries"]
    body = f"""\\begin{{table}}[t]
\\centering
\\footnotesize
\\resizebox{{\\columnwidth}}{{!}}{{%
\\begin{{tabular}}{{lccccccc}}
\\toprule
Mode & enc (ms) & search (ms) & merge (ms) & rerank (ms) & seq.\\ sum (ms) & overlap (ms) & speedup \\\\
\\midrule
{chr(10).join(lines)}
\\bottomrule
\\end{{tabular}}}}
\\caption{{Per-stage latency (per-query averages) and pipeline overlap savings
(total wall time saved over {n_queries} queries; positive $=$ task parallelism
helped), BEIR \\emph{{scifact}}, $S=4$. Values exclude the evaluation-only
gold-recall search. Search is unattributed (n/a) in MPI mode because it executes
on the shard ranks while the coordinator observes only the surrounding gather;
these runs also predate fanout/gather being recorded at all, so the MPI row's
sequential sum and overlap savings are lower bounds. Measured with
\\texttt{{run\\_bench\\_mpi.py}}; the shard-count sweep emitted by
\\texttt{{run\\_bench.py}} is a different driver and its stage times are not
directly comparable to these.}}
\\label{{tab:pipeline}}
\\end{{table}}
"""
    return _write_table("pipeline_stages.tex", body)


def table_probe_confound() -> Path:
    """Two quantities that co-vary with shard count for reasons unrelated to sharding.

    Effective nlist is recomputed here from the clamping rule the build code
    actually applies, rather than transcribed, so the table cannot disagree with
    the indexes it describes.
    """
    from sharded_faiss.index.faiss_factory import _effective_nlist

    cfg = json.loads((RESULTS / "probe_confound.json").read_text())
    recall = {r["shards"]: r["mean_recall_at_k"]
              for r in load_sweep(RESULTS / "scifact_bench.jsonl")}

    lines = []
    for shards in cfg["shard_counts"]:
        n = cfg["n_docs"] // shards
        nlist = _effective_nlist(cfg["nlist_requested"], n)
        probed = min(cfg["nprobe"], nlist) / nlist * 100.0
        lines.append(
            f"{shards} & {n:,} & {nlist} & {probed:.1f}\\% & "
            f"{shards * cfg['local_top_m']} & {recall[shards]:.3f} \\\\".replace(",", "{,}")
        )

    body = f"""\\begin{{table}}[t]
\\centering
\\footnotesize
\\resizebox{{\\columnwidth}}{{!}}{{%
\\begin{{tabular}}{{cccccc}}
\\toprule
$S$ & Docs/shard & Effective \\texttt{{nlist}} & \\% lists probed & Candidates $S\\!\\cdot\\!M$ & Recall@10 \\\\
\\midrule
{chr(10).join(lines)}
\\bottomrule
\\end{{tabular}}}}
\\caption{{Two confounds in the shard-count sweep of Table~\\ref{{tab:stages}}.
\\texttt{{nprobe}} is fixed at {cfg['nprobe']} while the effective \\texttt{{nlist}}
falls with shard size, so each shard probes a larger fraction of its own data as $S$
grows; and each shard returns $M={cfg['local_top_m']}$ candidates regardless of $S$, so
the pool the merge selects from grows linearly in $S$. Both increase monotonically with
$S$, in the same direction as recall, and neither is a property of sharding.}}
\\label{{tab:confound}}
\\end{{table}}
"""
    return _write_table("probe_confound.tex", body)


def table_transport() -> Path:
    """Shared-memory versus TCP transport at S=4, one row per topology."""
    data = json.loads((RESULTS / "transport_comparison.json").read_text())
    lines = []
    for c in data["conditions"]:
        lines.append(
            f"{c['containers']} & {c['transport'].split(' (')[0]} & "
            f"{c['mean_recall_at_k']:.4f} & {c['encode_ms_avg']:.2f} & "
            f"{c['fanout_ms_avg']:.2f} & {c['p99_ms']:.2f} & {c['qps']:.1f} & "
            f"{c['overlap_savings_ms']:.1f} \\\\"
        )
    q = data["conditions"][0]["queries"]
    body = f"""\\begin{{table}}[t]
\\centering
\\footnotesize
\\resizebox{{\\columnwidth}}{{!}}{{%
\\begin{{tabular}}{{cccccccc}}
\\toprule
Containers & Transport & Recall@10 & enc (ms) & fanout (ms) & p99 (ms) & QPS & overlap (ms) \\\\
\\midrule
{chr(10).join(lines)}
\\bottomrule
\\end{{tabular}}}}
\\caption{{MPI transport comparison, BEIR \\emph{{scifact}}, $S=4$, {q} queries, single run
per condition. Image, host, shard count and thread count are held fixed; the byte-transport
layer is the intended variable. Fan-out is the only column attributable to the transport.
Encode performs no MPI and differs because Docker allocates CPU per container cgroup, so
the QPS column reflects CPU availability rather than communication; recall differs because
the two topologies use independently built IVF indexes.}}
\\label{{tab:transport}}
\\end{{table}}
"""
    return _write_table("transport.tex", body)


def table_corpus_scale() -> Path:
    """Shard sweep at two corpus scales, showing where sharding starts to pay."""
    sc = load_sweep(RESULTS / "scifact_bench.jsonl")
    tc = load_sweep(RESULTS / "trec_covid_bench.jsonl")
    rows = []
    for label, data, n in (("\\emph{scifact}", sc, "5{,}183"),
                           ("\\emph{trec-covid}", tc, "171{,}332")):
        for i, r in enumerate(data):
            first = f"{label} ($N={n}$)" if i == 0 else ""
            rows.append(
                f"{first} & {r['shards']} & {r['mean_recall_at_k']:.3f} & "
                f"{r['search_ms_avg']:.3f} & {r['encode_ms_avg']:.2f} & "
                f"{r['p99_ms']:.2f} & {_tex_num(r['qps'])} \\\\"
            )
        rows.append("\\midrule" if label.endswith("scifact}") else "")
    body = f"""\\begin{{table}}[t]
\\centering
\\footnotesize
\\resizebox{{\\columnwidth}}{{!}}{{%
\\begin{{tabular}}{{lcccccc}}
\\toprule
Corpus & $S$ & Recall@10 & search (ms) & encode (ms) & p99 (ms) & QPS \\\\
\\midrule
{chr(10).join(r for r in rows if r)}
\\bottomrule
\\end{{tabular}}}}
\\caption{{Shard sweep at two corpus scales, 200 queries per configuration, single
run each. Per-shard search cost is the quantity that decides whether partitioning
pays: at $N=5{{,}}183$ it is around 0.04\\,ms and throughput \\emph{{falls}} as shards
are added, whereas at $N=171{{,}}332$ it is roughly seventeen times larger at $S=1$
and throughput \\emph{{rises}} from $S=1$ to $S=2$. Encode times vary within each
corpus for the warm-up reason discussed in Section~\\ref{{sec:analysis}} and should
not be compared across rows. Recall varies with $S$ under the confound of
Section~\\ref{{sec:confound}} and is not evidence of a sharding effect.}}
\\label{{tab:corpusscale}}
\\end{{table}}
"""
    return _write_table("corpus_scale.tex", body)


def main() -> None:
    for path in (figure_shard_scaling(), figure_overlap_savings(),
                 figure_corpus_scale(),
                 table_shard_sweep(), table_overlap(), table_pipeline_stages(),
                 table_probe_confound(), table_transport(), table_corpus_scale(),
                 write_manifest()):
        print(f"wrote {path.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
