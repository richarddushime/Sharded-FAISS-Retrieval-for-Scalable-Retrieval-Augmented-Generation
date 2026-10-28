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
    results/raw/scifact_bench.jsonl      — scripts/run_bench.py shard sweep
    results/raw/scaling_<kind>.jsonl     — scripts/run_scaling_sweep.sh strong scaling
    results/raw/bandwidth_probe.jsonl    — scripts/probe_bandwidth.py
    results/raw/pipeline_speedup.jsonl   — scripts/run_pipeline_speedup.sh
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

# Categorical slots 1-4 of the dataviz reference palette, in fixed order. Slots
# 3-4 sit below 3:1 contrast on white, so every series also carries its own marker
# and line style and the plotted values are tabulated (tables/scaling.tex).
BLUE = "#2a78d6"
ORANGE = "#eb6834"
AQUA = "#1baf7a"
YELLOW = "#eda100"
GREY = "#898781"

SCALING_KINDS = (("ivf_flat", "IVF-Flat"), ("ivf_sq8", "IVF-SQ8"), ("flat", "Flat (exact)"))
P_CORES = 4  # Apple M4: 4 performance + 6 efficiency cores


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



def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def load_scaling(kind: str) -> list[dict]:
    return load_jsonl(RESULTS / f"scaling_{kind}.jsonl")


def scaling_series(rows: list[dict]) -> tuple[float, list[dict]]:
    """Speedup T(1)/T(p) and wall time T(p) per parallel model; T(1) is the
    1-rank, 1-thread run.

    The hybrid series share their p=2 point with a pure series (2x1 is pure MPI,
    1x2 pure OpenMP) so each curve starts from the same sequential baseline.
    """
    t1 = next(r for r in rows if r["p"] == 1)["wall_median_s"]
    models = (
        ("Pure OpenMP (1 rank $\\times$ $p$ threads)", lambda r: r["ranks"] == 1, BLUE, "o", "-"),
        ("Pure MPI ($p$ ranks $\\times$ 1 thread)", lambda r: r["threads"] == 1, ORANGE, "s", "-"),
        ("Hybrid (2 ranks $\\times$ $p/2$ threads)", lambda r: r["ranks"] == 2, AQUA, "^", "--"),
        ("Hybrid ($p/2$ ranks $\\times$ 2 threads)", lambda r: r["threads"] == 2, YELLOW, "D", "--"),
    )
    series = []
    for label, keep, colour, marker, ls in models:
        pts = sorted((r for r in rows if keep(r)), key=lambda r: r["p"])
        series.append({
            "label": label, "colour": colour, "marker": marker, "ls": ls,
            "p": [r["p"] for r in pts],
            "speedup": [t1 / r["wall_median_s"] for r in pts],
            "lo": [t1 / max(r["wall_s"]) for r in pts],
            "hi": [t1 / min(r["wall_s"]) for r in pts],
            "t": [r["wall_median_s"] for r in pts],
            "t_min": [min(r["wall_s"]) for r in pts],
            "t_max": [max(r["wall_s"]) for r in pts],
        })
    return t1, series


def karp_flatt(speedup: float, p: int) -> float:
    """Experimentally determined serial fraction; growth with p signals overhead."""
    return (1.0 / speedup - 1.0 / p) / (1.0 - 1.0 / p)


def figure_speedup() -> Path:
    """Strong-scaling speedup and efficiency, pure OpenMP vs pure MPI vs hybrid."""
    bw = load_jsonl(RESULTS / "bandwidth_probe.jsonl")
    bw1 = next(b for b in bw if b["ranks"] == 1)["aggregate_gb_s"]

    fig, axes = plt.subplots(2, 3, figsize=(7.0, 4.6), sharex=True, sharey="row")
    for col, (kind, title) in enumerate(SCALING_KINDS):
        rows = load_scaling(kind)
        t1, series = scaling_series(rows)
        ax_s, ax_e = axes[0, col], axes[1, col]
        ideal = list(range(1, 11))
        ax_s.plot(ideal, ideal, color=GREY, ls=":", lw=1.0, label="Ideal ($S=p$)")
        ax_e.axhline(1.0, color=GREY, ls=":", lw=1.0)
        if kind == "flat":
            # Exact search streams the whole shard per query, so the process sweep
            # should follow the machine's aggregate bandwidth, measured separately.
            ax_s.plot([b["ranks"] for b in bw], [b["aggregate_gb_s"] / bw1 for b in bw],
                      color="#52514e", ls="-.", lw=1.0, label="DRAM bandwidth ratio")
        for ser in series:
            yerr = [[s - lo for s, lo in zip(ser["speedup"], ser["lo"], strict=True)],
                    [hi - s for s, hi in zip(ser["speedup"], ser["hi"], strict=True)]]
            ax_s.errorbar(ser["p"], ser["speedup"], yerr=yerr, color=ser["colour"],
                          marker=ser["marker"], ms=4, lw=1.4, ls=ser["ls"], elinewidth=0.8,
                          capsize=0, label=ser["label"])
            ax_e.plot(ser["p"], [s / p for s, p in zip(ser["speedup"], ser["p"], strict=True)],
                      color=ser["colour"], marker=ser["marker"], ms=4, lw=1.4, ls=ser["ls"])
        for ax in (ax_s, ax_e):
            ax.axvline(P_CORES + 0.5, color=GREY, lw=0.7, ls="--")
        ax_s.text(P_CORES + 0.65, 5.75, "E-cores\njoin", fontsize=6.5, color="#52514e", va="top")
        ax_s.set_title(f"{title}   $T(1)$ = {t1:.2f} s", fontsize=8.5)
        ax_e.set_xticks(ideal)
    axes[0, 0].set_ylim(0, 6)
    axes[0, 0].set_ylabel("Speedup $T(1)/T(p)$")
    axes[1, 0].set_ylim(0, 1.08)
    axes[1, 0].set_ylabel("Efficiency $S(p)/p$")
    handles, labels = axes[0, 2].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, fontsize=7, frameon=False,
               bbox_to_anchor=(0.5, 1.07))
    fig.supxlabel("Processing elements $p$ = ranks $\\times$ threads", fontsize=8.5)
    fig.tight_layout()
    out = OUT_DIR / "speedup_curves.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def figure_time_to_solution() -> Path:
    """Absolute wall time per pass T(p), which speedup hides.

    Each index's speedup is relative to its own T(1), so a compressed index with a
    slow baseline can show the steepest curve and still never be the fastest
    configuration. Exact Flat answers 480 queries per pass against 3,840 for the
    IVF indexes, so it gets its own panel rather than a shared time axis.
    """
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FormatStrFormatter, NullFormatter

    panels = ((("ivf_flat", "-", "IVF-Flat"), ("ivf_sq8", "--", "IVF-SQ8")),
              (("flat", "-", "Flat (exact)"),))
    # Fixed limits leave headroom for the legend and room below the fastest point
    # for its value label; plain-decimal ticks read better than 10^x on a short range.
    limits = (((0.1, 3.0), (0.1, 0.2, 0.5, 1, 2)), ((0.6, 2.5), (0.6, 0.8, 1, 1.5, 2)))
    fig, axes = plt.subplots(2, 1, figsize=(3.45, 4.6), sharex=True)
    for ax, kinds, (ylim, yticks) in zip(axes, panels, limits, strict=True):
        for kind, ls, label in kinds:
            _, series = scaling_series(load_scaling(kind))
            for ser in series[:3]:
                yerr = [[t - lo for t, lo in zip(ser["t"], ser["t_min"], strict=True)],
                        [hi - t for t, hi in zip(ser["t"], ser["t_max"], strict=True)]]
                ax.errorbar(ser["p"], ser["t"], yerr=yerr, color=ser["colour"],
                            marker=ser["marker"], ms=3.5, lw=1.2, ls=ls, elinewidth=0.8,
                            capsize=0, mfc=ser["colour"] if ls == "-" else "white")
            best = min((r for r in load_scaling(kind)), key=lambda r: r["wall_median_s"])
            # Right of the last point the label clears every curve; elsewhere below it.
            at_edge = best["p"] == max(r["p"] for r in load_scaling(kind))
            ax.annotate(f"{label.split(' (')[0]} best\n{best['wall_median_s']:.3f} s",
                        (best["p"], best["wall_median_s"]), textcoords="offset points",
                        xytext=(6, 0) if at_edge else (0, -16),
                        ha="left" if at_edge else "center", va="center",
                        fontsize=6.3, color="#52514e", linespacing=0.95)
        ax.set_yscale("log")
        ax.set_ylim(*ylim)
        ax.set_yticks(yticks)
        ax.yaxis.set_major_formatter(FormatStrFormatter("%g"))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.axvline(P_CORES + 0.5, color=GREY, lw=0.7, ls="--")
        ax.set_ylabel("$T(p)$ per pass (s)")
    queries = {kind: load_scaling(kind)[0]["queries"] for kind, _ in SCALING_KINDS}
    axes[0].set_title(f"(a) IVF indexes, {queries['ivf_flat']:,} queries per pass", fontsize=8.5)
    axes[1].set_title(f"(b) Exact Flat, {queries['flat']} queries per pass", fontsize=8.5)
    axes[1].set_xticks(range(1, 11))
    axes[1].set_xlabel("Processing elements $p$ = ranks $\\times$ threads")

    _, series = scaling_series(load_scaling("ivf_flat"))
    handles = [Line2D([], [], color=s["colour"], marker=s["marker"], ms=3.5, lw=1.2,
                      label=s["label"].split(" (")[0]) for s in series[:3]]
    handles += [Line2D([], [], color="#52514e", ls=ls, lw=1.2, label=label)
                for _, ls, label in panels[0]]
    axes[0].legend(handles=handles, fontsize=6.3, frameon=False, ncol=2, loc="upper right")
    fig.tight_layout()
    out = OUT_DIR / "time_to_solution.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def figure_single_machine_limits() -> Path:
    """(a) shared memory bandwidth vs processes; (b) where pure-MPI time goes."""
    bw = load_jsonl(RESULTS / "bandwidth_probe.jsonl")
    sq8 = sorted((r for r in load_scaling("ivf_sq8") if r["threads"] == 1), key=lambda r: r["ranks"])

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(3.45, 4.4))
    ranks = [b["ranks"] for b in bw]
    ax1.plot(ranks, [b["aggregate_gb_s"] for b in bw], color=BLUE, marker="o", ms=4, lw=1.4)
    for b in bw:
        if b["ranks"] in (1, 4, 8):
            ax1.annotate(f"{b['aggregate_gb_s']:.0f}", (b["ranks"], b["aggregate_gb_s"]),
                         textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7)
    ax1.axvline(P_CORES + 0.5, color=GREY, lw=0.7, ls="--")
    ax1.set_ylim(0, 130)
    ax1.set_xticks(ranks)
    ax1.set_xlabel("Processes streaming disjoint arrays")
    ax1.set_ylabel("Aggregate read GB/s")
    ax1.set_title("(a) DRAM bandwidth shared by all processes", fontsize=8.5)

    labels = [str(r["ranks"]) for r in sq8]
    comp = [r["phases_median_pass_s"]["coarse"] + r["phases_median_pass_s"]["scan"] for r in sq8]
    wait = [sum(r["phases_median_pass_s"][k] for k in ("bcast", "allgather", "gather")) for r in sq8]
    merge = [r["phases_median_pass_s"]["merge"] for r in sq8]
    kw = {"width": 0.62, "edgecolor": "white", "linewidth": 1.0}
    ax2.bar(labels, comp, color=BLUE, label="compute (coarse + scan)", **kw)
    ax2.bar(labels, wait, bottom=comp, color=ORANGE, label="MPI collectives incl. waiting", **kw)
    ax2.bar(labels, merge, bottom=[c + w for c, w in zip(comp, wait, strict=True)], color=AQUA,
            label="merge on rank 0", **kw)
    ax2.set_xlabel("MPI ranks (1 thread each)")
    ax2.set_ylabel("Rank-0 time per pass (s)")
    ax2.set_title("(b) Pure MPI, IVF-SQ8: where the time goes", fontsize=8.5)
    ax2.legend(fontsize=6.8, frameon=False)
    fig.tight_layout()
    out = OUT_DIR / "single_machine_limits.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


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


def load_repeated_sweep() -> dict[str, dict[int, list[dict]]]:
    """Repeated shard sweep grouped as {corpus: {shards: [rows over repetitions]}}."""
    grouped: dict[str, dict[int, list[dict]]] = {}
    for row in load_jsonl(RESULTS / "shard_sweep_repeated.jsonl"):
        grouped.setdefault(row["corpus"], {}).setdefault(row["shards"], []).append(row)
    return grouped


def _median(rows: list[dict], key: str) -> float:
    import statistics
    return statistics.median(r[key] for r in rows)


def figure_corpus_scale() -> Path:
    """Retrieval-only throughput and search time against shard count, both corpora.

    Medians over repetitions with min-max bars; panel (a) is normalised to each
    corpus's own S=1 median so the two directions are comparable.
    """
    sweep = load_repeated_sweep()
    series = [("scifact ($N$=5,183)", "scifact", BLUE, "o"),
              ("trec-covid ($N$=171,332)", "trec_covid", ORANGE, "s")]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.9, 2.6))
    for label, corpus, colour, mark in series:
        by_s = sweep[corpus]
        shards = sorted(by_s)
        base = _median(by_s[1], "qps")
        rel = [_median(by_s[s_], "qps") / base for s_ in shards]
        lo = [min(r["qps"] for r in by_s[s_]) / base for s_ in shards]
        hi = [max(r["qps"] for r in by_s[s_]) / base for s_ in shards]
        ax1.errorbar(shards, rel, yerr=[[m - a for m, a in zip(rel, lo, strict=True)],
                                        [b - m for m, b in zip(rel, hi, strict=True)]],
                     color=colour, marker=mark, ms=4.5, lw=1.4, capsize=0, elinewidth=0.8,
                     label=label)
        srch = [_median(by_s[s_], "search_ms_avg") for s_ in shards]
        ax2.plot(shards, srch, color=colour, marker=mark, ms=4.5, lw=1.4, label=label)
    ax1.axhline(1.0, color=GREY, linestyle="--", linewidth=0.8)
    ax1.set_xticks([1, 2, 4])
    ax1.set_ylim(0, 1.25)
    ax1.set_xlabel("Shards $S$")
    ax1.set_ylabel("QPS relative to $S{=}1$")
    ax1.set_title("(a) Retrieval-only throughput", fontsize=9)
    ax1.legend(fontsize=7, frameon=False, loc="lower left")
    ax2.set_ylim(0, None)
    ax2.set_xticks([1, 2, 4])
    ax2.set_xlabel("Shards $S$")
    ax2.set_ylabel("search per query, all shards (ms)")
    ax2.set_title("(b) Search time, shards searched in turn", fontsize=9)
    fig.tight_layout()
    out = OUT_DIR / "corpus_scale.pdf"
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
    def src(name: str) -> dict:
        return {"source": f"results/raw/{name}", "source_sha256": _sha256(RESULTS / name)}

    def srcs(*names: str) -> dict:
        return {"sources": {f"results/raw/{n}": _sha256(RESULTS / n) for n in names}}

    sweep = load_sweep(RESULTS / "scifact_bench.jsonl")
    scaling_files = [f"scaling_{kind}.jsonl" for kind, _ in SCALING_KINDS]
    speedups, walls = {}, {}
    for kind, _ in SCALING_KINDS:
        _, series = scaling_series(load_scaling(kind))
        speedups[kind] = {ser["label"]: [round(v, 4) for v in ser["speedup"]] for ser in series}
        walls[kind] = {ser["label"]: [round(v, 4) for v in ser["t"]] for ser in series[:3]}

    manifest = {
        "generated_by": "paper/gen_assets.py",
        "figures": {
            "scifact_scaling.pdf": {
                **src("scifact_bench.jsonl"),
                "recall_target": RECALL_TARGET,
                "plotted": [
                    {"shards": r["shards"],
                     "recall_at_10": round(r["mean_recall_at_k"], 6),
                     "qps": round(r["qps"], 4)}
                    for r in sweep
                ],
            },
            "corpus_scale.pdf": src("shard_sweep_repeated.jsonl"),
            "speedup_curves.pdf": {**srcs(*scaling_files, "bandwidth_probe.jsonl"),
                                   "plotted_speedup": speedups},
            "time_to_solution.pdf": {**srcs(*scaling_files), "plotted_wall_median_s": walls},
            "single_machine_limits.pdf": srcs("bandwidth_probe.jsonl", "scaling_ivf_sq8.jsonl"),
        },
        "tables": {
            "probe_confound.tex": src("probe_confound.json"),
            "transport.tex": src("transport_comparison.json"),
            "corpus_scale.tex": src("shard_sweep_repeated.jsonl"),
            "scaling.tex": srcs(*scaling_files),
            "pipeline_speedup.tex": src("pipeline_speedup.jsonl"),
            "docker_scaling.tex": src("docker/scaling_docker_ivf_flat.jsonl"),
        },
    }
    out = OUT_DIR / "figures.manifest.json"
    out.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return out


# LaTeX needs 1{,}589.1 rather than 1,589.1 for correct digit-group spacing
# in math mode; do the substitution once here rather than in every f-string.
def _words(n: int) -> str:
    """Small counts are spelled out in captions, as in the running text."""
    return {2: "two", 3: "three", 4: "four", 5: "five"}.get(n, str(n))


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
\\caption{{Two confounds in the \\emph{{scifact}} shard-count sweep of Table~\\ref{{tab:corpusscale}}.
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
    """Repeated shard sweep at both corpus scales (medians, QPS range)."""
    sweep = load_repeated_sweep()
    rows = []
    for label, corpus, n in (("\\emph{scifact}", "scifact", "5{,}183"),
                             ("\\emph{trec-covid}", "trec_covid", "171{,}332")):
        for i, shards in enumerate(sorted(sweep[corpus])):
            reps = sweep[corpus][shards]
            first = f"{label} ($N={n}$)" if i == 0 else ""
            qps = [r["qps"] for r in reps]
            rows.append(
                f"{first} & {shards} & {_median(reps, 'mean_recall_at_k'):.3f} & "
                f"{_median(reps, 'search_ms_avg'):.3f} & {_median(reps, 'p99_ms'):.2f} & "
                f"{_tex_num(_median(reps, 'qps'), 0)} & "
                f"{_tex_num(min(qps), 0)}--{_tex_num(max(qps), 0)} \\\\"
            )
        rows.append("\\midrule")
    rows.pop()
    n_reps = len(next(iter(sweep["scifact"].values())))
    n_q = next(iter(sweep["scifact"].values()))[0]["queries"]
    body = f"""\\begin{{table}}[t]
\\centering
\\footnotesize
\\resizebox{{\\columnwidth}}{{!}}{{%
\\begin{{tabular}}{{lcccccc}}
\\toprule
Corpus & $S$ & Recall@10 & search (ms) & p99 (ms) & QPS & QPS range \\\\
\\midrule
{chr(10).join(rows)}
\\bottomrule
\\end{{tabular}}}}
\\caption{{Shard sweep of the serving path at two corpus scales: median of {_words(n_reps)} runs with
alternating shard order, {n_q} queries each, encoder warmed up, BM25 off. QPS is
retrieval-only (search and merge). \\emph{{search}} is the time per query summed over all
shards, which this driver searches in turn on one thread. Recall varies with $S$ under the
confound of Section~\\ref{{sec:confound}} and is not evidence of a sharding effect.}}
\\label{{tab:corpusscale}}
\\end{{table}}
"""
    return _write_table("corpus_scale.tex", body)


def table_scaling() -> Path:
    """Speedup at each p per index and parallel model, with T(1), the absolute time
    T(10) and Karp-Flatt e(10)."""
    lines = []
    for kind, title in SCALING_KINDS:
        rows = load_scaling(kind)
        t1, series = scaling_series(rows)
        for i, ser in enumerate(series[:3]):
            by_p = dict(zip(ser["p"], ser["speedup"], strict=True))
            t_by_p = dict(zip(ser["p"], ser["t"], strict=True))
            # 2x1 is the pure-MPI p=2 point; repeating it on the hybrid row would
            # suggest a separate measurement.
            cells = ["--" if (i == 2 and p == 2) or p not in by_p else f"{by_p[p]:.2f}"
                     for p in (2, 4, 6, 8, 10)]
            t10 = f"{t_by_p[10]:.3f}" if 10 in t_by_p else "--"
            kf = f"{karp_flatt(by_p[10], 10):.2f}" if 10 in by_p else "--"
            model = ser["label"].split(" (")[0]
            first = f"{title} & {t1:.2f}" if i == 0 else " & "
            lines.append(f"{first} & {model} & " + " & ".join(cells) + f" & {t10} & {kf} \\\\")
        lines.append("\\midrule")
    lines.pop()
    q = {kind: load_scaling(kind)[0]["queries"] for kind, _ in SCALING_KINDS}
    body = f"""\\begin{{table}}[t]
\\centering
\\footnotesize
\\resizebox{{\\columnwidth}}{{!}}{{%
\\begin{{tabular}}{{lcl ccccc cc}}
\\toprule
Index & $T(1)$ (s) & Model & $p{{=}}2$ & 4 & 6 & 8 & 10 & $T(10)$ (s) & $e(10)$ \\\\
\\midrule
{chr(10).join(lines)}
\\bottomrule
\\end{{tabular}}}}
\\caption{{Strong-scaling speedup $T(1)/T(p)$ of the retrieval kernel on \\emph{{trec-covid}}
($N=171{{,}}332$), median of five timed passes after one warm-up pass;
{_tex_num(q['ivf_flat'], 0)} queries for the IVF indexes and {q['flat']} for exact search.
$T(1)$ and $T(10)$ are absolute times per pass, so speedups compare only within an index.
Hybrid is 2 ranks $\\times$ $p/2$ threads. $e(10)$ is the Karp--Flatt serial
fraction at $p=10$. Scores are identical to the sequential run for every $p$; document
identifiers differ only among duplicate documents tied at the top-$k$ boundary.}}
\\label{{tab:scaling}}
\\end{{table}}
"""
    return _write_table("scaling.tex", body)


def table_pipeline_speedup() -> Path:
    """Measured pipeline speedup against a sequential run, beside its bound."""
    import statistics as st

    rows = load_jsonl(RESULTS / "pipeline_speedup.jsonl")
    stages = ("encode", "search", "fanout", "gather", "merge", "rerank")
    lines = []
    for mode, label in (("standalone", "Standalone"), ("mpi", "MPI ($S{+}1$ ranks)")):
        seq = [r for r in rows if r["mode"] == mode and r["schedule"] == "sequential"]
        pipe = [r for r in rows if r["mode"] == mode and r["schedule"] == "pipelined"]
        t_seq = st.median(r["wall_s"] for r in seq)
        t_pipe = st.median(r["wall_s"] for r in pipe)
        per_stage = {s_: st.median(r[f"{s_}_ms_avg"] for r in seq) for s_ in stages}
        total = sum(per_stage.values())
        bound = total / max(per_stage.values())
        naive = st.median(r["pipeline_speedup"] for r in pipe)
        lines.append(
            f"{label} & {t_seq:.2f} & {t_pipe:.2f} & {t_seq / t_pipe:.2f}$\\times$ & "
            f"{bound:.2f}$\\times$ & {naive:.2f}$\\times$ & "
            f"{100 * per_stage['encode'] / total:.0f}\\% \\\\"
        )
    r0 = rows[0]
    reps = sum(1 for r in rows if r["mode"] == "standalone" and r["schedule"] == "sequential")
    body = f"""\\begin{{table}}[t]
\\centering
\\footnotesize
\\resizebox{{\\columnwidth}}{{!}}{{%
\\begin{{tabular}}{{lcccccc}}
\\toprule
Mode & $T_\\mathrm{{seq}}$ (s) & $T_\\mathrm{{pipe}}$ (s) & measured & bound & stage-sum/wall & encode share \\\\
\\midrule
{chr(10).join(lines)}
\\bottomrule
\\end{{tabular}}}}
\\caption{{Pipeline (task-parallel) speedup, BEIR \\emph{{scifact}}, $S={r0['shards']}$,
{int(r0['queries'])} queries, median of {_words(reps)} runs per cell, encoder warmed up before timing.
\\emph{{Measured}} is $T_\\mathrm{{seq}}/T_\\mathrm{{pipe}}$ for the same stage code run
sequentially and pipelined; \\emph{{bound}} is $\\sum_i t_i/\\max_i t_i$ from the sequential
stage times; \\emph{{stage-sum/wall}} is the overlap-based estimate
$\\sum_i T_{{\\mathrm{{stage}},i}}/T_\\mathrm{{wall}}$ from the pipelined run, which counts the
slow-down of stages under contention as overlap and therefore overstates the gain.}}
\\label{{tab:pipespeedup}}
\\end{{table}}
"""
    return _write_table("pipeline_speedup.tex", body)



def table_docker_scaling() -> Path:
    """Container-per-rank (TCP) against one container (shared memory), IVF-Flat kernel.

    Each configuration is launched several times; the table reports the median over
    launches of each launch's median pass.
    """
    import statistics

    rows = load_jsonl(RESULTS / "docker" / "scaling_docker_ivf_flat.jsonl")
    groups: dict[tuple[str, int, int], list[dict]] = {}
    for r in rows:
        groups.setdefault((r["topology"], r["ranks"], r["threads"]), []).append(r)

    def wall(topo: str, rk: int, th: int) -> float:
        return statistics.median(r["wall_median_s"] for r in groups[(topo, rk, th)])

    def cells(topo: str, rk: int, th: int) -> str:
        runs = groups[(topo, rk, th)]
        comm = statistics.median(
            sum(r["phases_median_pass_s"][k] for k in ("bcast", "allgather", "gather"))
            / r["wall_median_s"] for r in runs)
        return f"{wall(topo, rk, th):.3f} & {wall(topo, 1, 1) / wall(topo, rk, th):.2f} & {100 * comm:.0f}\\%"

    tcp, shm = "docker-per-rank-tcp", "docker-1container-shm"
    configs = sorted({(rk, th) for (_, rk, th) in groups}, key=lambda c: (c[0] * c[1], c[0]))
    lines = [f"{rk}$\\times${th} & {cells(tcp, rk, th)} & {cells(shm, rk, th)} \\\\"
             for rk, th in configs]
    launches = len(groups[(tcp, 1, 1)])
    q = rows[0]["queries"]
    body = f"""\\begin{{table}}[t]
\\centering
\\footnotesize
\\resizebox{{\\columnwidth}}{{!}}{{%
\\begin{{tabular}}{{lcccccc}}
\\toprule
 & \\multicolumn{{3}}{{c}}{{one rank per container (TCP)}} & \\multicolumn{{3}}{{c}}{{one container (shared memory)}} \\\\
$r\\times t$ & $T$ (s) & $S$ & comm. & $T$ (s) & $S$ & comm. \\\\
\\midrule
{chr(10).join(lines)}
\\bottomrule
\\end{{tabular}}}}
\\caption{{Container-per-rank simulation of the IVF-Flat kernel, {_tex_num(q, 0)} queries, inside the Docker
Linux virtual machine: median over {_words(launches)} launches, each the median of five timed passes. \\emph{{comm.}} is rank~0's share of a
pass spent in the collectives, including waiting. All containers share one host, so the
comparison isolates TCP messaging between isolated ranks, not per-node memory bandwidth.}}
\\label{{tab:docker}}
\\end{{table}}
"""
    return _write_table("docker_scaling.tex", body)


def main() -> None:
    for path in (figure_shard_scaling(), figure_corpus_scale(),
                 figure_speedup(), figure_time_to_solution(), figure_single_machine_limits(),
                 table_probe_confound(), table_transport(),
                 table_corpus_scale(), table_scaling(), table_pipeline_speedup(),
                 table_docker_scaling(),
                 write_manifest()):
        print(f"wrote {path.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
