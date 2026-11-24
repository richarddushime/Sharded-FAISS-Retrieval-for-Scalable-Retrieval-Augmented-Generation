"""Regenerate the paper's figures and tables from the measured results in results/.

Every value is read from a tracked result file at run time, so the figures and
tables cannot drift from the evidence: this file contains no measured numbers.

    python paper/gen_assets.py           # or: make figures

Outputs:
    paper/figures/*.pdf                    plots
    paper/figures/figures.manifest.json    which measurements went into which plot
    paper/tables/*.tex                     \\input-able LaTeX tables

Sources:
    results/raw/scaling_<kind>.jsonl     — scripts/run_scaling_sweep.sh strong scaling
    results/raw/shard_sweep_repeated.jsonl — scripts/run_shard_sweep_repeated.sh
    results/raw/probe_confound.json        — confound table (with the scifact rows of the shard sweep)
    results/raw/transport_comparison.json, docker/ — scripts/docker_mpi_sim.sh,
                                           scripts/run_scaling_docker.sh
    results/raw/bandwidth_probe.jsonl    — scripts/probe_bandwidth.py
    results/raw/pipeline_speedup.jsonl   — scripts/run_pipeline_speedup.sh
    results/raw/weak_scaling_<kind>.jsonl — scripts/run_weak_scaling.sh
    results/raw/compute_probe.json       — scripts/probe_compute.py
    results/raw/encoder_scaling.jsonl    — scripts/run_encoder_scaling.py
    results/raw/pipeline_encoders.jsonl  — scripts/run_pipeline_encoders.sh
"""
from __future__ import annotations

import hashlib
import json
import os
import statistics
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
        })
    return t1, series


def karp_flatt(speedup: float, p: int) -> float:
    """Experimentally determined serial fraction; growth with p signals overhead."""
    return (1.0 / speedup - 1.0 / p) / (1.0 - 1.0 / p)


def figure_speedup() -> Path:
    """Strong-scaling speedup and efficiency, pure OpenMP vs pure MPI vs hybrid."""
    bw = load_jsonl(RESULTS / "bandwidth_probe.jsonl")
    bw1 = next(b for b in bw if b["ranks"] == 1)["aggregate_gb_s"]

    fig, axes = plt.subplots(2, 3, figsize=(7.0, 4.1), sharex=True, sharey="row")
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


BYTES_PER_VECTOR = {"ivf_flat": 1536, "ivf_sq8": 384, "flat": 1536}  # d=384: float32, 8-bit


def roofline_points() -> list[dict]:
    """Achieved scan rate of each index on 1 and 10 OpenMP threads.

    IVF scans are counted at the mean cell size N*nprobe/L, so the rates are
    estimates; useful work is 2d flops per scored vector for every index.
    """
    points = []
    for kind, title in SCALING_KINDS:
        for r in load_scaling(kind):
            if r["ranks"] != 1 or r["threads"] not in (1, 10):
                continue
            vectors = r["n_docs"] if kind == "flat" else r["n_docs"] * r["nprobe"] / r["nlist"]
            scan = r["phases_median_pass_s"]["scan"]
            flops = r["queries"] * vectors * 2 * 384
            points.append({"kind": kind, "title": title, "threads": r["threads"],
                           "intensity": 2 * 384 / BYTES_PER_VECTOR[kind],
                           "gflop_s": flops / scan / 1e9})
    return points


def figure_single_machine_limits() -> Path:
    """One row of the single-host limits: (a) shared DRAM bandwidth, (b) where
    pure-MPI time goes, (c) roofline of the three scans, (d) weak scaling."""
    import numpy as np

    bw = load_jsonl(RESULTS / "bandwidth_probe.jsonl")
    bw1 = next(b for b in bw if b["ranks"] == 1)["aggregate_gb_s"]
    bw_max = max(b["aggregate_gb_s"] for b in bw)
    ceil = {(r["kernel"], r["threads"]): r["gflop_s"]
            for r in json.loads((RESULTS / "compute_probe.json").read_text())["rows"]}
    sq8 = sorted((r for r in load_scaling("ivf_sq8") if r["threads"] == 1), key=lambda r: r["ranks"])

    fig, (ax_bw, ax_mpi, ax_roof, ax_weak) = plt.subplots(1, 4, figsize=(7.1, 2.3))
    small = {"fontsize": 6}

    ranks = [b["ranks"] for b in bw]
    ax_bw.plot(ranks, [b["aggregate_gb_s"] for b in bw], color=BLUE, marker="o", ms=3.5, lw=1.3)
    for b in bw:
        if b["ranks"] in (1, 4, 8):
            ax_bw.annotate(f"{b['aggregate_gb_s']:.0f}", (b["ranks"], b["aggregate_gb_s"]),
                           textcoords="offset points", xytext=(0, 5), ha="center", **small)
    ax_bw.axvline(P_CORES + 0.5, color=GREY, lw=0.7, ls="--")
    ax_bw.set_ylim(0, 130)
    ax_bw.set_xticks([1, 2, 4, 6, 8, 10])
    ax_bw.set_xlabel("Processes")
    ax_bw.set_ylabel("Aggregate read GB/s")
    ax_bw.set_title("(a) Shared DRAM bandwidth")

    labels = [str(r["ranks"]) for r in sq8]
    comp = [r["phases_median_pass_s"]["coarse"] + r["phases_median_pass_s"]["scan"] for r in sq8]
    wait = [sum(r["phases_median_pass_s"][k] for k in ("bcast", "allgather", "gather")) for r in sq8]
    merge = [r["phases_median_pass_s"]["merge"] for r in sq8]
    kw = {"width": 0.66, "edgecolor": "white", "linewidth": 0.8}
    ax_mpi.bar(labels, comp, color=BLUE, label="compute", **kw)
    ax_mpi.bar(labels, wait, bottom=comp, color=ORANGE, label="MPI + wait", **kw)
    ax_mpi.bar(labels, merge, bottom=[c + w for c, w in zip(comp, wait, strict=True)], color=AQUA,
               label="merge", **kw)
    ax_mpi.set_xlabel("MPI ranks (1 thread each)")
    ax_mpi.set_ylabel("Rank-0 time per pass (s)")
    ax_mpi.set_title("(b) Pure MPI, IVF-SQ8")
    ax_mpi.legend(frameon=False, loc="upper right", **small)

    x = np.logspace(-1, 1, 200)
    roofs = ((bw1, ceil["float32", 1], "-"), (bw_max, ceil["float32", 10], "--"))
    for gbs, peak, ls in roofs:
        ax_roof.plot(x, np.minimum(gbs * x, peak), color="#52514e", lw=1.0, ls=ls)
        ax_roof.text(9.5, peak * 1.12, f"float {peak:.0f}", color="#52514e", ha="right", **small)
    for threads in (1, 10):
        peak = ceil["sq8", threads]
        ax_roof.axhline(peak, xmin=0.5, color=ORANGE, lw=0.9, ls=":")
        ax_roof.text(9.5, peak * 1.12, f"SQ8 {peak:.1f}", color=ORANGE, ha="right", **small)
    styles = {"ivf_flat": (BLUE, "o"), "ivf_sq8": (ORANGE, "s"), "flat": (AQUA, "^")}
    # Flat and IVF-Flat share an intensity; offset them horizontally so both stay visible.
    nudge = {"ivf_flat": 0.92, "ivf_sq8": 1.0, "flat": 1.08}
    for pt in roofline_points():
        colour, marker = styles[pt["kind"]]
        filled = pt["threads"] == 10
        ax_roof.plot(pt["intensity"] * nudge[pt["kind"]], pt["gflop_s"], marker=marker, ms=4,
                     color=colour, mfc=colour if filled else "white", ls="none",
                     label=pt["title"] if not filled else None)
    ax_roof.set_xscale("log")
    ax_roof.set_yscale("log")
    ax_roof.set_xlim(0.1, 10)
    ax_roof.set_ylim(1, 600)
    ax_roof.set_xlabel("Arithmetic intensity (flop/B)")
    ax_roof.set_ylabel("GFLOP/s")
    ax_roof.set_title("(c) Roofline of the scan")
    ax_roof.legend(frameon=False, loc="upper left", handletextpad=0.2, **small)

    models = (("OpenMP", lambda r: r["ranks"] == 1, BLUE, "o"),
              ("MPI", lambda r: r["threads"] == 1, ORANGE, "s"),
              ("Hybrid", lambda r: r["ranks"] == 2 or r["p"] == 1, AQUA, "^"))
    for kind, ls, name in (("ivf_sq8", "-", "IVF-SQ8"), ("ivf_flat", "--", "IVF-Flat")):
        rows = load_jsonl(RESULTS / f"weak_scaling_{kind}.jsonl")
        t1 = next(r for r in rows if r["p"] == 1)["wall_median_s"]
        for label, keep, colour, marker in models:
            pts = sorted((r for r in rows if keep(r)), key=lambda r: r["p"])
            ax_weak.plot([r["p"] for r in pts], [t1 / r["wall_median_s"] for r in pts],
                         color=colour, marker=marker, ms=3, lw=1.1, ls=ls,
                         mfc=colour if ls == "-" else "white",
                         label=label if kind == "ivf_sq8" else None)
        top = max(t1 / r["wall_median_s"] for r in rows if r["p"] == 10)
        ax_weak.text(10.3, top, name, va="center", **small)
    ax_weak.axvline(P_CORES + 0.5, color=GREY, lw=0.7, ls="--")
    ax_weak.axhline(1.0, color=GREY, ls=":", lw=1.0)
    ax_weak.set_ylim(0, 1.08)
    ax_weak.set_xlim(0.5, 12.6)
    ax_weak.set_xticks([1, 2, 4, 6, 8, 10])
    ax_weak.set_xlabel("Processing elements $p$")
    ax_weak.set_ylabel("Weak efficiency $T(1)/T(p)$")
    ax_weak.set_title("(d) Weak scaling")
    ax_weak.legend(loc="upper right", facecolor="white", edgecolor="none", framealpha=1, **small)

    for ax in (ax_bw, ax_mpi, ax_roof, ax_weak):
        ax.title.set_fontsize(7.5)
        ax.xaxis.label.set_fontsize(7)
        ax.yaxis.label.set_fontsize(7)
        ax.tick_params(labelsize=6.5)
    fig.tight_layout(w_pad=0.6)
    # The on-screen slope of a roof depends on the final axes size, so the labels are
    # rotated only after layout; the two roofs are close, so one label sits above its
    # line and the other below.
    for (gbs, _, _), above in zip(roofs, (False, True), strict=True):
        (x0, y0), (x1, y1) = ax_roof.transData.transform([(0.12, gbs * 0.12), (0.3, gbs * 0.3)])
        ax_roof.text(0.16 if above else 0.2, gbs * (0.16 * 1.25 if above else 0.2 * 0.42),
                     f"{gbs:.0f} GB/s", color="#52514e",
                     rotation=np.degrees(np.arctan2(y1 - y0, x1 - x0)), rotation_mode="anchor",
                     **small)
    out = OUT_DIR / "single_machine_limits.pdf"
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

    scaling_files = [f"scaling_{kind}.jsonl" for kind, _ in SCALING_KINDS]
    speedups = {}
    for kind, _ in SCALING_KINDS:
        _, series = scaling_series(load_scaling(kind))
        speedups[kind] = {ser["label"]: [round(v, 4) for v in ser["speedup"]] for ser in series}

    manifest = {
        "generated_by": "paper/gen_assets.py",
        "figures": {
            "speedup_curves.pdf": {**srcs(*scaling_files, "bandwidth_probe.jsonl"),
                                   "plotted_speedup": speedups},
            "single_machine_limits.pdf": {
                **srcs(*scaling_files, "bandwidth_probe.jsonl", "compute_probe.json",
                       "weak_scaling_ivf_flat.jsonl", "weak_scaling_ivf_sq8.jsonl"),
                "plotted_gflop_s": [{k: (round(v, 3) if isinstance(v, float) else v)
                                     for k, v in pt.items()} for pt in roofline_points()],
            },
        },
        "tables": {
            "encoder_scaling.tex": src("encoder_scaling.jsonl"),
            "pipeline_encoders.tex": src("pipeline_encoders.jsonl"),
            "probe_confound.tex": srcs("probe_confound.json", "shard_sweep_repeated.jsonl"),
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


def _words(n: int) -> str:
    """Small counts are spelled out in captions, as in the running text."""
    return {2: "two", 3: "three", 4: "four", 5: "five"}.get(n, str(n))


def _tex_num(value: float, decimals: int = 1) -> str:
    """Thousands separator as {,}, which LaTeX spaces correctly in math mode."""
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
    # Recall does not vary between the repeated runs (same indexes and queries), so the
    # median is the value of every run.
    sweep = [r for r in load_jsonl(RESULTS / "shard_sweep_repeated.jsonl") if r["corpus"] == "scifact"]
    recall = {s: statistics.median(r["mean_recall_at_k"] for r in sweep if r["shards"] == s)
              for s in {r["shards"] for r in sweep}}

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
\\caption{{Two confounds in the \\emph{{scifact}} shard-count sweep (Table~\\ref{{tab:corpusscale}}):
at \\texttt{{nprobe}}={cfg['nprobe']}, the fraction of each shard's lists probed and the merged
candidate pool $S\\cdot M$ both grow with $S$, in the same direction as recall.}}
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
\\caption{{MPI transport comparison, \\emph{{scifact}}, $S=4$, {q} queries, single run per
condition with image, host, shard count and thread count fixed. Only fan-out is attributable
to the transport; encode times include the model load and run on the CPU inside the Linux
virtual machine.}}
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
alternating shard order, {n_q} queries each, encoder warmed up, BM25 off. QPS is retrieval-only
(search and merge); \\emph{{search}} is the time per query summed over the shards, searched in
turn on one thread. Recall varies with $S$ under the confound of
Section~\\ref{{sec:confound}}.}}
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
\\caption{{Strong-scaling speedup $T(1)/T(p)$ of the retrieval kernel on \\emph{{trec-covid}},
median of five timed passes after one warm-up pass; {_tex_num(q['ivf_flat'], 0)} queries for
the IVF indexes and {q['flat']} for exact search. $T(1)$ and $T(10)$ are absolute times per pass;
hybrid is 2 ranks $\\times$ $p/2$ threads; $e(10)$ is the Karp--Flatt serial fraction at
$p=10$.}}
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
\\caption{{Pipeline (task-parallel) speedup, \\emph{{scifact}}, $S={r0['shards']}$,
{int(r0['queries'])} queries, median of {_words(reps)} runs, encoder warmed up.
\\emph{{Measured}} is $T_\\mathrm{{seq}}/T_\\mathrm{{pipe}}$ for the same stage code;
\\emph{{bound}} is $\\sum_i t_i/\\max_i t_i$ from the sequential stage times;
\\emph{{stage-sum/wall}} is the overlap estimate $\\sum_i T_{{\\mathrm{{stage}},i}}/T_\\mathrm{{wall}}$,
which overstates the gain (Section~\\ref{{sec:correctness}}).}}
\\label{{tab:pipespeedup}}
\\end{{table}}
"""
    return _write_table("pipeline_speedup.tex", body)


def table_pipeline_encoders() -> Path:
    """End-to-end throughput with encoder replicas inside the MPI pipeline.

    Speedup is against the sequential schedule with the same yield setting, so the
    yield effect and the replica effect are reported separately.
    """
    import statistics as st
    from collections import defaultdict

    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in load_jsonl(RESULTS / "pipeline_encoders.jsonl"):
        key = (r["mpi_yield_when_idle"], r["schedule"], r["encoder_ranks"], r["gpu_share"],
               r["encode_queue_depth"])
        groups[key].append(r)
    seq = {k[0]: st.median(r["qps"] for r in v) for k, v in groups.items() if k[1] == "sequential"}
    lines = []
    for key in sorted(groups, key=lambda k: (k[0], k[1] == "pipelined", k[2], -k[4], k[3])):
        yld, schedule, enc, share, depth = key
        v = groups[key]
        qps = [r["qps"] for r in v]
        encoder = "GPU" if enc == 0 else f"GPU + {enc} CPU ({100 * share:.0f}\\%)"
        lines.append(
            f"{schedule.capitalize()} & {encoder} & {'yes' if yld == '1' else 'no'} & "
            f"{depth if schedule == 'pipelined' else '--'} & "
            f"{st.median(qps):.0f} ({min(qps):.0f}--{max(qps):.0f}) & "
            f"{st.median(qps) / seq[yld]:.2f}$\\times$ & "
            f"{st.median(r['p99_ms'] for r in v):.1f} \\\\"
        )
    r0 = next(iter(groups.values()))[0]
    reps = min(len(v) for v in groups.values())
    body = f"""\\begin{{table}}[t]
\\centering
\\footnotesize
\\setlength{{\\tabcolsep}}{{3pt}}
\\resizebox{{\\columnwidth}}{{!}}{{%
\\begin{{tabular}}{{llccccc}}
\\toprule
Schedule & Encoder & yield & queue & QPS (min--max) & vs.\\ seq. & p99 (ms) \\\\
\\midrule
{chr(10).join(lines)}
\\bottomrule
\\end{{tabular}}}}
\\caption{{Encoder replicas inside the MPI serving pipeline: \\emph{{scifact}}, $S={r0['shards']}$
shard ranks, {r0['queries']} queries, median of {_words(reps)} runs separated by 20\\,s cool-down
periods in alternating order, because the passively cooled machine slows under sustained load.
\\emph{{GPU + $E$ CPU (f)}}: the GPU encodes the fraction $f$ of the micro-batches and $E$ CPU
ranks the rest; \\emph{{yield}}: Open MPI's \\texttt{{mpi\\_yield\\_when\\_idle}};
\\emph{{queue}}: encode-queue depth. Speedup is against the sequential schedule with the same
yield setting.}}
\\label{{tab:pipeenc}}
\\end{{table}}
"""
    return _write_table("pipeline_encoders.tex", body)


def table_encoder_scaling() -> Path:
    """Aggregate encoder rate of data-parallel replicas against the single GPU."""
    rows = load_jsonl(RESULTS / "encoder_scaling.jsonl")
    gpu = next(r for r in rows if r["device"] == "mps")["ms_per_query"]
    names = {"mps": "GPU (MPS)", "cpu": "CPU replicas"}
    lines = []
    for r in rows:
        name = names.get(r["device"], f"GPU + {r['ranks'] - 1} CPU")
        share = f"{100 * r['gpu_share']:.0f}\\%" if r.get("gpu_share") else "--"
        lines.append(f"{name} & {r['ranks']} & {share} & {r['ms_per_query']:.2f} & "
                     f"{gpu / r['ms_per_query']:.2f}$\\times$ \\\\")
    r0 = rows[0]
    body = f"""\\begin{{table}}[t]
\\centering
\\footnotesize
\\begin{{tabular}}{{lcccc}}
\\toprule
Encoder replicas & ranks & GPU share & ms/query & vs.\\ GPU \\\\
\\midrule
{chr(10).join(lines)}
\\bottomrule
\\end{{tabular}}
\\caption{{Data-parallel query encoding over MPI ranks: {r0['queries']} \\emph{{scifact}}
passages split statically over the ranks, batch {r0['batch']}, one torch thread per CPU
rank, median of {len(r0['wall_s'])} timed passes between barriers. \\emph{{GPU share}} is the
fraction encoded by rank~0 on the GPU, the rest is split evenly over the CPU ranks.}}
\\label{{tab:encoder}}
\\end{{table}}
"""
    return _write_table("encoder_scaling.tex", body)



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
\\caption{{Container-per-rank simulation of the IVF-Flat kernel ({_tex_num(q, 0)} queries) in the
Docker Linux virtual machine: median of {_words(launches)} launches, each the median of five
passes. \\emph{{comm.}} is rank~0's share of a pass inside the collectives, including waiting.
All containers share one host, so the comparison isolates TCP messaging, not per-node memory
bandwidth.}}
\\label{{tab:docker}}
\\end{{table}}
"""
    return _write_table("docker_scaling.tex", body)


def main() -> None:
    for path in (figure_speedup(), figure_single_machine_limits(),
                 table_encoder_scaling(), table_pipeline_encoders(),
                 table_probe_confound(), table_transport(),
                 table_corpus_scale(), table_scaling(), table_pipeline_speedup(),
                 table_docker_scaling(),
                 write_manifest()):
        print(f"wrote {path.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
