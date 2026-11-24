"""Explainer images for the article: five per stage, index construction plus the four
query-pipeline stages, written to Articles/images/.

Every number drawn comes from running this repository's code on the BEIR scifact corpus
(indexes/scifact/s4, built by scripts/build_index.py), and the values recomputed here for
the drawings are asserted equal to the library's own output.

    OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE HF_HUB_OFFLINE=1 \
        .venv/bin/python Articles/make_stage_images.py

The OpenMP variables avoid the torch/faiss duplicate-runtime crash on macOS
(docs/failures.md); HF_HUB_OFFLINE uses the model cached in .cache/huggingface.
"""
from __future__ import annotations

import collections
import heapq
import json
import math
import textwrap
from pathlib import Path

import faiss
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

from sharded_faiss.config import IndexConfig  # noqa: E402
from sharded_faiss.embed.encoder import Encoder  # noqa: E402
from sharded_faiss.index.faiss_factory import _effective_nlist, build_index  # noqa: E402
from sharded_faiss.merge.topk import CandidateList, merge_topk, merge_topk_batch  # noqa: E402
from sharded_faiss.rerank.bm25 import BM25Index, _tokenize  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "Articles" / "images"
INDEX_ROOT = ROOT / "indexes" / "scifact" / "s4"
MODEL = "sentence-transformers/all-MiniLM-L6-v2"
QUERY_ID = 159  # its relevant document is in the dense top-10 and BM25 moves it to rank 1
S, K, M, BATCH = 4, 10, 50, 16

# Validated default palette of the dataviz skill (light mode).
SURFACE, INK, INK2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
GRID, AXIS, NEUTRAL = "#e1e0d9", "#c3c2b7", "#f0efec"
SHARD = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]   # categorical slots 1-4
THREAD = ["#e87ba4", "#008300", "#6250d6", "#e34948"]  # slots 5-8, kept apart from shards
BLUE, BLUE_DARK, ORANGE, GRAY = "#2a78d6", "#104281", "#eb6834", "#c3c2b7"
SEQ = LinearSegmentedColormap.from_list(
    "seq", [SURFACE, "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
DIV = LinearSegmentedColormap.from_list(
    "div", ["#104281", "#3987e5", "#cde2fb", NEUTRAL, "#f6c9c8", "#e34948", "#9b2423"])


def label_ink(fill: str) -> str:
    return INK if fill in ("#eda100",) else "#ffffff"


plt.rcParams.update({
    "font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"],
    "font.size": 11,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": False, "grid.color": GRID, "grid.linewidth": 0.8,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2,
    "ytick.labelcolor": INK2, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE, "legend.frameon": False,
})
MONO = "Menlo"
FIG_W, FIG_H = 12.0, 6.75


# ---------------------------------------------------------------- data -------------

def load_data() -> dict:
    docs = [json.loads(line) for line in open(ROOT / "data/scifact.jsonl")]
    queries = [json.loads(line) for line in open(ROOT / "data/scifact_queries.jsonl")]
    qrels: dict[int, set[int]] = {}
    for line in list(open(ROOT / "data/scifact_qrels_test.tsv"))[1:]:
        q, c, _ = line.split("\t")
        qrels.setdefault(int(q), set()).add(int(c))
    qi = next(i for i, q in enumerate(queries) if q["id"] == QUERY_ID)
    return {"docs": docs, "texts": {d["id"]: d["text"] for d in docs},
            "queries": queries, "qrels": qrels, "qi": qi, "qtext": queries[qi]["text"]}


def compute() -> dict:
    D = load_data()
    shards = [faiss.read_index(str(INDEX_ROOT / f"shard_{s:04d}/faiss.index")) for s in range(S)]
    shard_ids = [np.load(INDEX_ROOT / f"shard_{s:04d}/ids.npy") for s in range(S)]
    shard_vecs = [np.load(INDEX_ROOT / f"shard_{s:04d}/vectors.npy") for s in range(S)]
    D.update(shard_ids=shard_ids, shard_vecs=shard_vecs, shards=shards)
    ivfs = [faiss.extract_index_ivf(ix) for ix in shards]
    D["nlist"], D["nprobe"] = ivfs[0].nlist, ivfs[0].nprobe

    enc = Encoder(MODEL, device="cpu")
    Q = enc.encode_texts([q["text"] for q in D["queries"]])
    q = Q[D["qi"]]
    D["Q"], D["q"] = Q, q

    # Stage 1: the same Transformer -> mean pooling -> L2 normalise steps the
    # sentence-transformers model applies, unrolled so each step can be drawn.
    import torch
    from transformers import AutoModel

    st = enc._lazy_model()
    tok = st.tokenizer(D["qtext"], return_tensors="pt")
    D["tokens"] = st.tokenizer.convert_ids_to_tokens(tok["input_ids"][0])
    D["token_ids"] = tok["input_ids"][0].tolist()
    bert = AutoModel.from_pretrained(MODEL, attn_implementation="eager").eval()
    with torch.no_grad():
        out = bert(**tok, output_attentions=True)
    D["attn_first"] = out.attentions[0][0].mean(0).numpy()
    D["attn_last"] = out.attentions[-1][0].mean(0).numpy()
    D["n_layers"], D["n_heads"] = len(out.attentions), out.attentions[0].shape[1]
    H = out.last_hidden_state[0].numpy()
    pooled = H.mean(0)
    D["hidden"], D["pooled"] = H, pooled
    D["normed"] = pooled / np.linalg.norm(pooled)
    assert np.dot(D["normed"], q) > 0.9999, "unrolled encoder disagrees with Encoder"
    b0 = (D["qi"] // BATCH) * BATCH
    D["batch_rows"] = (b0, b0 + BATCH)

    # Stage 2: shard search. All shards are searched for all queries (top-M each).
    res = [ix.search(Q, M) for ix in shards]
    D["res"] = res
    qrel = sorted(D["qrels"][QUERY_ID])
    D["rel"] = rel = qrel[0]
    s_rel = rel % S
    ivf = ivfs[s_rel]
    centroids = ivf.quantizer.reconstruct_n(0, ivf.nlist)
    _, assign = ivf.quantizer.search(shard_vecs[s_rel], 1)
    cent_scores = centroids @ q
    probed = np.argsort(-cent_scores)[: ivf.nprobe]
    sizes = np.array([ivf.invlists.list_size(i) for i in range(ivf.nlist)])
    in_probe = np.isin(assign[:, 0], probed)
    D["scanned"], D["in_probe"] = int(in_probe.sum()), in_probe
    D.update(s_rel=s_rel, centroids=centroids, assign=assign[:, 0], cent_scores=cent_scores,
             probed=probed, list_sizes=sizes)
    D["list_sizes_all"] = [np.array([v.invlists.list_size(i) for i in range(v.nlist)]) for v in ivfs]

    # Stage 3: merge for the example query, with an instrumented copy of merge_topk.
    qi = D["qi"]
    cands = [CandidateList(ids=res[s][1][qi], scores=res[s][0][qi]) for s in range(S)]
    merged = merge_topk(cands, K)
    trace, heap = [], []
    for s, cl in enumerate(cands):
        for j, (sc, did) in enumerate(zip(cl.scores.tolist(), cl.ids.tolist(), strict=False)):
            before = heap[0][0] if len(heap) == K else None
            if len(heap) < K:
                heapq.heappush(heap, (sc, did))
                act = "push"
            elif sc > heap[0][0]:
                heapq.heapreplace(heap, (sc, did))
                act = "replace"
            else:
                act = "reject"
            trace.append((s, j, sc, did, act, before, heap[0][0] if len(heap) == K else None))
    assert [d for _, d in sorted(heap, reverse=True)] == merged.ids.tolist()
    D.update(cands=cands, merged=merged, trace=trace, heap=list(heap))
    D["partials"] = [merge_topk(cands[:2], K), merge_topk(cands[2:], K)]
    assert merge_topk(D["partials"], K).ids.tolist() == merged.ids.tolist()

    all_ids = np.concatenate(shard_ids)
    all_vecs = np.concatenate(shard_vecs)
    exact = all_ids[np.argsort(-(Q @ all_vecs.T), axis=1)[:, :K]]
    D["exact_q"] = exact[qi]
    recall_by_m = []
    for m in range(1, M + 1):
        ids_cat = np.concatenate([res[s][1][:, :m] for s in range(S)], axis=1)
        sc_cat = np.concatenate([res[s][0][:, :m] for s in range(S)], axis=1)
        got, _ = merge_topk_batch(ids_cat, sc_cat, K)
        recall_by_m.append(np.mean([len(set(g) & set(e)) / K for g, e in zip(got, exact, strict=False)]))
    D["recall_by_m"] = np.array(recall_by_m)

    # Stage 4: BM25 over the merged top-k, decomposed per query term.
    bm = BM25Index.build([d["text"] for d in D["docs"]], [d["id"] for d in D["docs"]])
    q_tokens = _tokenize(D["qtext"])
    df = collections.Counter()
    for toks in bm._doc_tokens:
        for t in set(toks):
            df[t] += 1
    D.update(bm=bm, q_tokens=q_tokens, df={t: df[t] for t in q_tokens},
             idf={t: bm._idf.get(t, 0.0) for t in q_tokens}, avgdl=bm._avg_dl, N=len(bm._doc_tokens))
    contrib = np.zeros((K, len(q_tokens)))
    for r, did in enumerate(merged.ids.tolist()):
        toks = bm._doc_tokens[bm._id_to_idx[did]]
        tf, dl = collections.Counter(toks), len(toks)
        for c, t in enumerate(q_tokens):
            idf = bm._idf.get(t, 0.0)
            f = tf.get(t, 0)
            denom = f + bm.k1 * (1 - bm.b + bm.b * dl / max(bm._avg_dl, 1.0))
            contrib[r, c] = idf * f * (bm.k1 + 1) / max(denom, 1e-9)
        assert abs(contrib[r].sum() - bm._score_doc(q_tokens, bm._id_to_idx[did])) < 1e-9
    D["contrib"] = contrib
    D["reranked"] = bm.rerank(D["qtext"], merged.ids.tolist(), K)

    def first_rel_rank(lst, rels):
        return next((i + 1 for i, d in enumerate(lst) if d in rels), None)

    better = worse = same = 0
    rr_dense, rr_bm = [], []
    for i, qq in enumerate(D["queries"]):
        rels = D["qrels"].get(qq["id"], set())
        mids = merge_topk([CandidateList(ids=res[s][1][i], scores=res[s][0][i]) for s in range(S)], K).ids.tolist()
        rids = bm.rerank(qq["text"], mids, K)
        a, b = first_rel_rank(mids, rels), first_rel_rank(rids, rels)
        rr_dense.append(1 / a if a else 0.0)
        rr_bm.append(1 / b if b else 0.0)
        if a:
            better += b < a
            worse += b > a
            same += b == a
    D.update(mrr_dense=np.mean(rr_dense), mrr_bm=np.mean(rr_bm), better=better, worse=worse, same=same)

    # Index construction: the four families of faiss_factory.build_index on shard 0.
    v0, i0 = shard_vecs[0], shard_ids[0]
    flat = build_index(IndexConfig(kind="flat"), v0, i0)
    _, truth = flat.search(Q, K)
    fam = {}
    for kind in ("flat", "ivf_flat", "hnsw_flat", "ivf_pq"):
        ix = flat if kind == "flat" else build_index(IndexConfig(kind=kind), v0, i0)
        _, got = ix.search(Q, K)
        rec = np.mean([len(set(g) & set(t)) / K for g, t in zip(got, truth, strict=False)])
        fam[kind] = {"bytes_per_vec": faiss.serialize_index(ix).size / ix.ntotal, "recall": rec, "index": ix}
    D["families"] = fam

    pq_ivf = faiss.downcast_index(faiss.extract_index_ivf(fam["ivf_pq"]["index"]))
    pos = int(np.where(i0 == next(d for d in merged.ids.tolist() if d % S == 0))[0][0])
    x = v0[pos:pos + 1]
    _, a = pq_ivf.quantizer.search(x, 1)
    cent = pq_ivf.quantizer.reconstruct(int(a[0, 0]))
    resid = x - cent
    codes = pq_ivf.pq.compute_codes(resid)
    recon = pq_ivf.pq.decode(codes) + cent
    D["pq"] = {"doc": int(i0[pos]), "x": x[0], "resid": resid[0], "codes": codes[0],
               "recon": recon[0], "m": pq_ivf.pq.M, "dsub": pq_ivf.pq.dsub, "nbits": pq_ivf.pq.nbits,
               "rel_err": float(np.linalg.norm(recon - x) / np.linalg.norm(x))}

    # IndexIDMap2: the wrapped index returns shard-local positions, the wrapper global ids.
    idm = []
    for s in range(S):
        inner = faiss.downcast_index(shards[s].index)
        _, pos_ = inner.search(q[None, :], 5)
        _, gid = shards[s].search(q[None, :], 5)
        id_map = faiss.vector_to_array(shards[s].id_map)
        assert (id_map[pos_[0]] == gid[0]).all()
        idm.append((pos_[0].tolist(), gid[0].tolist()))
    D["idmap"] = idm
    return D


# ---------------------------------------------------------------- drawing kit -------

STAGES = {
    0: ("OFFLINE BUILD · INDEX CONSTRUCTION", "src/sharded_faiss/index/faiss_factory.py"),
    1: ("STAGE 1 · ENCODE", "src/sharded_faiss/embed/encoder.py"),
    2: ("STAGE 2 · SHARDED ANN SEARCH", "scripts/run_bench_mpi.py, src/sharded_faiss/index/search.py"),
    "2b": ("STAGE 2 · MPI REPLIES: COLLECTIVE VS POINT-TO-POINT", "scripts/run_bench_mpi.py"),
    "model": ("SCALING MODEL", "scripts/run_bench.py (fit_scaling_law), scripts/fit_shard_sweep.py"),
    3: ("STAGE 3 · MERGE", "src/sharded_faiss/merge/topk.py"),
    4: ("STAGE 4 · BM25 RERANK", "src/sharded_faiss/rerank/bm25.py"),
}


DATA_NOTE = f"Data: BEIR scifact, 5,183 documents in 4 shards, query #{QUERY_ID}"


def new_fig(stage, step: int | None, title: str, subtitle: str, data_note: str = DATA_NOTE):
    fig = plt.figure(figsize=(FIG_W, FIG_H))
    kicker, src = STAGES[stage]
    counter = f"   {step}/5" if step else ""
    fig.text(0.04, 0.95, kicker + counter, fontsize=10, color=MUTED, weight="bold", va="top")
    fig.text(0.04, 0.905, title, fontsize=19, color=INK, weight="bold", va="top")
    fig.text(0.04, 0.835, subtitle, fontsize=11.5, color=INK2, va="top", linespacing=1.4)
    fig.text(0.04, 0.012, f"Code: {src}   ·   {data_note}", fontsize=8.5, color=MUTED)
    return fig


def canvas(fig, rect=(0.04, 0.07, 0.92, 0.68)):
    ax = fig.add_axes(rect)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    return ax


def box(ax, x, y, w, h, text="", fc=NEUTRAL, ec="none", tc=INK, fs=10.5, weight="normal",
        family=None, radius=1.2, ha="center"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={radius}",
                                fc=fc, ec=ec, lw=1.0))
    if text:
        tx = x + w / 2 if ha == "center" else x + 1.2
        ax.text(tx, y + h / 2, text, ha=ha, va="center", fontsize=fs, color=tc,
                weight=weight, family=family, linespacing=1.35)


def arrow(ax, x1, y1, x2, y2, color=MUTED, text="", fs=9.5, lw=1.4, rad=0.0, tpos=0.5, toff=(0, 2.2)):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=12,
                                 color=color, lw=lw, connectionstyle=f"arc3,rad={rad}"))
    if text:
        ax.text(x1 + (x2 - x1) * tpos + toff[0], y1 + (y2 - y1) * tpos + toff[1], text,
                ha="center", va="bottom", fontsize=fs, color=INK2)


def tidy(ax, grid_axis="y"):
    if grid_axis:
        ax.grid(True, axis=grid_axis)
        ax.set_axisbelow(True)
    ax.tick_params(length=0)


def save(fig, name: str):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=150)
    plt.close(fig)
    print("wrote", OUT / name)


def spread(ys, gap):
    """End-label positions: the ys in their original order, nudged apart by at least gap."""
    order = np.argsort(ys)
    out = np.array(ys, dtype=float)
    for a, b in zip(order[:-1], order[1:], strict=False):
        out[b] = max(out[b], out[a] + gap)
    return out


def tok_label(t: str) -> str:
    return t.replace("##", "")


# ---------------------------------------------------------------- stage 0 ----------

FAMILY_TEXT = {
    "flat": ("flat", "IndexFlat", "Every vector, as is.\nSearch: score all n vectors (exact)."),
    "ivf_flat": ("ivf_flat", "IndexIVFFlat", "k-means cells + full vectors per cell.\nSearch: scan the nprobe nearest cells."),
    "hnsw_flat": ("hnsw_flat", "IndexHNSWFlat", "Full vectors + a navigable graph (M = 32).\nSearch: greedy walk over the graph."),
    "ivf_pq": ("ivf_pq", "IndexIVFPQ", "k-means cells + 32-byte PQ codes.\nSearch: scan cells with compressed codes."),
}


def s0_families(D):
    fig = new_fig(0, 1, "Four index families, chosen by IndexConfig.kind",
                  "build_index() builds shard 0's 1,296 vectors four ways; recall@10 is against flat over the 300 "
                  "scifact queries (nprobe = 16, HNSW M = 32).\nSizes include fixed parts (centroids, PQ codebooks) "
                  "spread over only 1,296 vectors, and ivf_pq's codebooks are under-trained at this size.")
    kinds = list(FAMILY_TEXT)
    fam = D["families"]
    ax = canvas(fig, (0.04, 0.09, 0.46, 0.62))
    ax.set_ylim(0, 4)
    for r, kd in enumerate(kinds):
        y = 3 - r
        name, cls, desc = FAMILY_TEXT[kd]
        box(ax, 0, y + 0.12, 24, 0.76, f"{name}\n", fc=NEUTRAL, tc=INK, fs=12, weight="bold")
        ax.text(12, y + 0.33, cls, ha="center", va="center", fontsize=9, color=MUTED, family=MONO)
        ax.text(27, y + 0.5, desc, ha="left", va="center", fontsize=10, color=INK2, linespacing=1.5)
    ys = np.arange(4)[::-1] + 0.5
    for i, (key, xlabel, fmt, xmax) in enumerate([
            ("bytes_per_vec", "Index size per vector (bytes)", "{:,.0f} B", None),
            ("recall", "Recall@10 vs flat", "{:.3f}", 1.12)]):
        a = fig.add_axes((0.55 + i * 0.23, 0.09, 0.19, 0.62))
        vals = [fam[k][key] for k in kinds]
        a.barh(ys, vals, height=0.42, color=BLUE)
        for yv, v in zip(ys, vals, strict=False):
            a.text(v, yv, "  " + fmt.format(v), va="center", fontsize=10, color=INK)
        a.set_ylim(0, 4)
        a.set_yticks([])
        a.set_xlim(0, xmax or max(vals) * 1.35)
        a.set_title(xlabel, fontsize=11)
        a.spines["left"].set_visible(False)
        tidy(a, "x")
    save(fig, "stage0_index_1_families.png")


def s0_nlist(D):
    fig = new_fig(0, 2, "How many IVF cells? nlist is clamped to the shard size",
                  "_effective_nlist() takes the smallest of the requested 4096, n // 39 (≥ 39 training points per centroid),\n"
                  "4·√n (FAISS's heuristic) and n. Small shards therefore get few, well-trained cells.")
    ax = fig.add_axes((0.08, 0.12, 0.62, 0.6))
    n = np.unique(np.logspace(1, 6.2, 400).astype(int))
    bounds = [("requested nlist = 4096", np.full(n.shape, 4096.0)),
              ("n // 39", np.maximum(1, n // 39)),
              ("4·√n", np.maximum(1, (4 * np.sqrt(n)).astype(int))),
              ("n", n.astype(float))]
    label_at = {"requested nlist = 4096": (220, 4096 * 1.35, "center"), "n // 39": (2.6e5, 2.6e5 / 39 * 1.3, "right"),
                "4·√n": (8e5, 4 * math.sqrt(8e5) * 1.35, "center"), "n": (40, 40 * 1.6, "right")}
    for label, y in bounds:
        ax.plot(n, y, color=GRAY, lw=1.2)
        xi, yi, ha = label_at[label]
        ax.text(xi, yi, label, color=MUTED, fontsize=9.5, ha=ha)
    eff = np.array([_effective_nlist(4096, int(v)) for v in n])
    ax.plot(n, eff, color=BLUE, lw=2.4)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Vectors in the shard, n")
    ax.set_ylabel("IVF cells, nlist")
    ax.set_ylim(1, 2e4)
    tidy(ax, "both")
    points = [("scifact, S = 4", 1296, (14, -30), "left"), ("trec-covid, S = 4", 171332 // 4, (14, -30), "left"),
              ("trec-covid, S = 1", 171332, (14, -30), "left")]
    for label, nv, off, ha in points:
        e = _effective_nlist(4096, nv)
        ax.plot([nv], [e], "o", ms=8, color=BLUE, mec=SURFACE, mew=2)
        ax.annotate(f"{label}\n{nv:,} → {e:,} cells", (nv, e), xytext=off, textcoords="offset points",
                    ha=ha, fontsize=9.5, color=INK)
    ax.text(3e4, 150, "effective nlist", color=BLUE, fontsize=10.5, weight="bold", ha="left")
    side = canvas(fig, (0.73, 0.12, 0.25, 0.6))
    frac = D["scanned"] / len(D["shard_ids"][D["s_rel"]])
    box(side, 4, 52, 92, 44, f"This project's indexes\n\nscifact shard: n = 1,296\nnlist = {D['nlist']}, "
        f"nprobe = {D['nprobe']}\n→ the example query scans\n{frac:.0%} of shard {D['s_rel']}'s vectors", fc=NEUTRAL, fs=10.5, ha="left")
    box(side, 4, 4, 92, 42, "Why the floor of 39\n\nk-means needs enough points\nper centroid; with fewer,\n"
        "cells are noisy and recall\ndrops for the same nprobe.", fc=NEUTRAL, fs=10.5, ha="left")
    save(fig, "stage0_index_2_nlist.png")


def s0_train_add(D):
    fig = new_fig(0, 3, "IVF build: train the quantizer, then add every vector to a cell",
                  "train() runs k-means on the shard's own vectors; add_with_ids() files each vector, with its global id, "
                  "under its nearest\ncentroid. The bars are the real inverted-list sizes of the four scifact shards.")
    ax = canvas(fig, (0.04, 0.08, 0.36, 0.66))
    steps = [("1  train(vectors)", f"k-means on 1,296 vectors\n→ {D['nlist']} centroids (IndexFlat, IP)"),
             ("2  add_with_ids(vectors, ids)", "vector → nearest centroid's\ninverted list, stored with its id"),
             ("3  index.nprobe = 16", "set at build time; search scans\nthe 16 cells nearest the query")]
    for i, (h, t) in enumerate(steps):
        y = 70 - i * 33
        box(ax, 0, y, 96, 27, "", fc=NEUTRAL)
        ax.text(3, y + 19.5, h, fontsize=11, weight="bold", color=INK, family=MONO, va="center")
        ax.text(3, y + 8.5, t, fontsize=10, color=INK2, va="center", linespacing=1.4)
        if i < 2:
            arrow(ax, 48, y, 48, y - 5.5)
    a = fig.add_axes((0.46, 0.12, 0.51, 0.58))
    width = 0.2
    nl = D["nlist"]
    for s in range(S):
        sz = np.sort(D["list_sizes_all"][s])[::-1]
        a.bar(np.arange(nl) + (s - 1.5) * width, sz, width=width * 0.9, color=SHARD[s], label=f"shard {s}")
    mean = 1296 / nl
    a.axhline(mean, color=INK2, lw=1)
    a.text(nl - 0.5, mean + 2, f"mean {mean:.0f} vectors per cell", ha="right", fontsize=9.5, color=INK2)
    a.set_xlabel(f"Inverted lists of each shard, largest first ({nl} per shard)")
    a.set_ylabel("Vectors in the list")
    a.set_xticks([])
    a.legend(loc="upper right", ncols=4, fontsize=9.5, handlelength=1)
    tidy(a)
    save(fig, "stage0_index_3_train_add.png")


def s0_pq(D):
    P = D["pq"]
    fig = new_fig(0, 4, f"ivf_pq: a 1,536-byte vector stored as {P['m']} bytes",
                  f"Product quantization splits the residual (vector − its cell centroid) into {P['m']} sub-vectors of "
                  f"{P['dsub']} dims. Each is replaced by the\nid of its nearest of 2^{P['nbits']} = 256 learned "
                  f"sub-centroids: one byte. Shown: document {P['doc']} from shard 0.")
    lim = float(np.abs(np.concatenate([P["x"], P["recon"]])).max())
    rows = [("original vector  (384 × float32 = 1,536 B)", P["x"], 0.60),
            ("residual = vector − centroid of its IVF cell", P["resid"], 0.44)]
    for label, vec, y in rows:
        a = fig.add_axes((0.06, y, 0.88, 0.07))
        a.imshow(vec[None, :], aspect="auto", cmap=DIV, vmin=-lim, vmax=lim)
        a.set_yticks([])
        a.set_xticks([])
        for b in range(1, P["m"]):
            a.axvline(b * P["dsub"] - 0.5, color=SURFACE, lw=1.2)
        a.set_title(label, fontsize=10.5, pad=4)
        for sp in a.spines.values():
            sp.set_visible(False)
    a = fig.add_axes((0.06, 0.26, 0.88, 0.08))
    a.set_xlim(0, P["m"])
    a.set_ylim(0, 1)
    a.axis("off")
    a.set_title(f"PQ codes  ({P['m']} × uint8 = {P['m']} B)", fontsize=10.5, pad=4, loc="left")
    for j, c in enumerate(P["codes"]):
        a.add_patch(FancyBboxPatch((j + 0.06, 0.08), 0.88, 0.84, boxstyle="round,pad=0,rounding_size=0.08",
                                   fc=NEUTRAL, ec="none"))
        a.text(j + 0.5, 0.5, str(int(c)), ha="center", va="center", fontsize=9, family=MONO, color=INK)
    a = fig.add_axes((0.06, 0.1, 0.88, 0.07))
    a.imshow(P["recon"][None, :], aspect="auto", cmap=DIV, vmin=-lim, vmax=lim)
    a.set_yticks([])
    a.set_xticks([])
    for sp in a.spines.values():
        sp.set_visible(False)
    a.set_title(f"decoded: centroid + sub-centroids   (relative error {P['rel_err']:.0%}: 256 sub-centroids per slot are "
                 f"trained on only 1,296 vectors here; FAISS asks for ≥ 9,984)", fontsize=10.5, pad=4)
    save(fig, "stage0_index_4_pq.png")


def s0_idmap(D):
    fig = new_fig(0, 5, "IndexIDMap2: shard-local positions become global document ids",
                  "Inside each shard FAISS numbers vectors 0 … 1,295 in insertion order, so position 7 means a different "
                  "document on every shard.\nThe wrapper stores the id passed to add_with_ids() and returns it; that is what "
                  "makes the four lists comparable at the merge.")
    ax = canvas(fig, (0.04, 0.06, 0.92, 0.7))
    ax.text(1, 95, "Top-5 for the query, per shard", fontsize=11, weight="bold", color=INK)
    col_x = [1, 25, 49, 73]
    for s in range(S):
        x0 = col_x[s]
        box(ax, x0, 82, 23, 8, f"shard {s}", fc=SHARD[s], tc=label_ink(SHARD[s]), fs=11, weight="bold")
        ax.text(x0 + 5.5, 77, "inner index\nposition", ha="center", va="center", fontsize=8.5, color=MUTED)
        ax.text(x0 + 17.5, 77, "IndexIDMap2\nglobal id", ha="center", va="center", fontsize=8.5, color=MUTED)
        pos, gid = D["idmap"][s]
        for r, (p, g) in enumerate(zip(pos, gid, strict=False)):
            y = 64 - r * 9.5
            box(ax, x0, y, 11, 7.5, f"{p}", fc=NEUTRAL, fs=11, family=MONO)
            arrow(ax, x0 + 11.6, y + 3.75, x0 + 12.6, y + 3.75, lw=1.0)
            box(ax, x0 + 13, y, 10, 7.5, f"{g}", fc=SURFACE, ec=SHARD[s], fs=11, family=MONO, weight="bold")
    ax.text(1, 6, "Shard s holds ids s, s+4, s+8, …  (id mod 4, src/sharded_faiss/shard/partition.py), so here global id = 4 × position + s.\n"
            "Without the wrapper, the merge would rank bare positions from four unrelated numbering schemes.",
            fontsize=10, color=INK2, va="center", linespacing=1.5)
    save(fig, "stage0_index_5_idmap.png")


# ---------------------------------------------------------------- stage 1 ----------

def s1_tokenize(D):
    toks, tids = D["tokens"], D["token_ids"]
    fig = new_fig(1, 1, "Tokenize: text becomes WordPiece ids",
                  "all-MiniLM-L6-v2 lower-cases the query and splits it into a 30,522-word vocabulary. Rare words "
                  "break into pieces (## marks a\ncontinuation); [CLS] and [SEP] frame the sequence.")
    ax = canvas(fig)
    ax.text(50, 92, f"“{D['qtext']}”", ha="center", fontsize=15, color=INK, style="italic")
    arrow(ax, 50, 86, 50, 74, text="tokenizer(query)", toff=(9, -3.5))
    n = len(toks)
    w = 96 / n
    for i, (t, tid) in enumerate(zip(toks, tids, strict=False)):
        x = 2 + i * w
        special = t.startswith("[")
        piece = t.startswith("##")
        fc = NEUTRAL if special else ("#cde2fb" if piece else BLUE)
        tc = INK2 if special else (INK if piece else "#ffffff")
        box(ax, x + 0.3, 50, w - 0.6, 18, t, fc=fc, tc=tc, fs=10 if len(t) < 8 else 7.5, weight="bold")
        ax.text(x + w / 2, 44, str(tid), ha="center", fontsize=9, color=MUTED, family=MONO)
    ax.text(2, 37, "token id", fontsize=9, color=MUTED, ha="left")
    for i, (label, fc) in enumerate([("whole word", BLUE), ("##piece = continuation", "#cde2fb"),
                                     ("[CLS] / [SEP] = special", NEUTRAL)]):
        box(ax, 2 + i * 24, 14, 3, 7, "", fc=fc)
        ax.text(6 + i * 24, 17.5, label, va="center", fontsize=10.5, color=INK2)
    save(fig, "stage1_encode_1_tokenize.png")


def s1_attention(D):
    toks = [tok_label(t) for t in D["tokens"]]
    fig = new_fig(1, 2, f"{D['n_layers']} transformer layers mix context with self-attention",
                  f"Each layer has {D['n_heads']} attention heads; every token can attend to every other. Shown: weights "
                  "averaged over heads. In layer 1 many tokens\nlook at the token just before them (the off-diagonal); in "
                  f"layer {D['n_layers']} attention concentrates on [CLS] and a few content tokens.")
    vmax = max(D["attn_first"].max(), D["attn_last"].max())
    for i, (A, name) in enumerate([(D["attn_first"], "Layer 1"), (D["attn_last"], f"Layer {D['n_layers']}")]):
        a = fig.add_axes((0.11 + i * 0.42, 0.14, 0.33, 0.57))
        im = a.imshow(A, cmap=SEQ, vmin=0, vmax=vmax)
        a.set_xticks(range(len(toks)), toks, rotation=60, ha="right", fontsize=8.5)
        a.set_yticks(range(len(toks)), toks, fontsize=8.5)
        a.set_title(f"{name}   ·   row attends to column")
        a.tick_params(length=0)
        for sp in a.spines.values():
            sp.set_visible(False)

    cax = fig.add_axes((0.9, 0.3, 0.012, 0.3))
    cb = fig.colorbar(im, cax=cax)
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0, labelsize=8.5)
    cb.set_label("attention weight", color=INK2, fontsize=9)
    save(fig, "stage1_encode_2_attention.png")


def s1_pool(D):
    H = D["hidden"]
    toks = [tok_label(t) for t in D["tokens"]]
    fig = new_fig(1, 3, "Mean pooling: one vector per token → one vector per query",
                  f"The last layer outputs a 384-d vector for each of the {len(toks)} tokens (rows). Sentence-transformers "
                  "averages them over the\ntokens, which gives a single 384-d embedding for the whole query.")
    lim = float(np.percentile(np.abs(H), 99))
    a = fig.add_axes((0.14, 0.36, 0.8, 0.36))
    im = a.imshow(H, aspect="auto", cmap=DIV, vmin=-lim, vmax=lim)
    a.set_yticks(range(len(toks)), toks, fontsize=8.5)
    a.set_xticks([0, 95, 191, 287, 383], ["1", "96", "192", "288", "384"])
    a.tick_params(length=0)
    a.set_title("last_hidden_state  (tokens × 384)")
    for sp in a.spines.values():
        sp.set_visible(False)
    a2 = fig.add_axes((0.14, 0.1, 0.8, 0.065))
    a2.imshow(D["pooled"][None, :], aspect="auto", cmap=DIV, vmin=-lim / 3, vmax=lim / 3)
    a2.set_yticks([0], ["mean"], fontsize=9.5)
    a2.set_xticks([0, 95, 191, 287, 383], ["1", "96", "192", "288", "384"])
    a2.tick_params(length=0)
    for sp in a2.spines.values():
        sp.set_visible(False)
    a2.set_title("pooled = mean over tokens  (1 × 384, colour scale ×3)", fontsize=10.5)
    fig.text(0.08, 0.235, "↓  mean over rows", fontsize=10.5, color=INK2)
    cax = fig.add_axes((0.955, 0.4, 0.01, 0.28))
    cb = fig.colorbar(im, cax=cax)
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0, labelsize=8)
    save(fig, "stage1_encode_3_mean_pool.png")


def s1_normalize(D):
    p, v = D["pooled"], D["normed"]
    rel_vec = None
    for s in range(S):
        hit = np.where(D["shard_ids"][s] == D["rel"])[0]
        if hit.size:
            rel_vec = D["shard_vecs"][s][hit[0]]
    cos = float(v @ rel_vec)
    fig = new_fig(1, 4, "L2-normalize: unit length, so inner product = cosine",
                  "normalize_embeddings=True divides the pooled vector by its length. Every query and document vector "
                  "then has |v| = 1, so the\nindexes can use plain inner product (metric = \"ip\") and still rank by cosine "
                  "similarity.")
    for i, (vec, title) in enumerate([(p, f"pooled vector, |v| = {np.linalg.norm(p):.3f}"),
                                      (v, f"normalized vector, |v| = {np.linalg.norm(v):.3f}")]):
        a = fig.add_axes((0.07, 0.44 - i * 0.33, 0.6, 0.24))
        a.bar(np.arange(384), vec, width=1.0, color=BLUE)
        a.axhline(0, color=AXIS, lw=0.8)
        a.set_xlim(-1, 384)
        a.set_title(title, fontsize=11)
        a.set_xticks([0, 95, 191, 287, 383], ["1", "96", "192", "288", "384"])
        tidy(a)
    ax = canvas(fig, (0.71, 0.1, 0.27, 0.6))
    box(ax, 0, 52, 100, 46, "", fc=NEUTRAL)
    ax.text(6, 88, "Why it matters", fontsize=11.5, weight="bold", color=INK, va="center")
    ax.text(6, 70, "q · d = |q| |d| cos θ\n        = cos θ  when |q| = |d| = 1", fontsize=10.5,
            color=INK2, va="center", linespacing=1.6)
    box(ax, 0, 2, 100, 44, "", fc=NEUTRAL)
    ax.text(6, 37, "This query", fontsize=11.5, weight="bold", color=INK, va="center")
    ax.text(6, 20, f"q · d{D['rel']} = {cos:.3f}\n(the relevant document,\n from the scifact qrels)",
            fontsize=10.5, color=INK2, va="center", linespacing=1.5)
    save(fig, "stage1_encode_4_normalize.png")


def s1_batch(D):
    b0, b1 = D["batch_rows"]
    Qb = D["Q"][b0:b1]
    fig = new_fig(1, 5, "Micro-batch: 16 queries leave Stage 1 as one 16 × 384 matrix",
                  "Thread-1 encodes a batch at a time (on the Apple GPU in the measured runs) and puts it in a bounded "
                  "queue, so it can run up to\n3 batches ahead of Stage 2. Encoding is about 89% of end-to-end query time "
                  "on the M4, which caps the pipeline speedup at 1.12×.")
    lim = float(np.abs(Qb).max())
    a = fig.add_axes((0.06, 0.1, 0.5, 0.6))
    a.imshow(Qb, aspect="auto", cmap=DIV, vmin=-lim, vmax=lim)
    a.set_yticks(range(BATCH), [f"#{D['queries'][b0 + i]['id']}" for i in range(BATCH)], fontsize=8)
    a.set_xticks([0, 191, 383], ["1", "192", "384"])
    a.tick_params(length=0)
    a.set_title("Q: float32, 16 × 384 = 24 KiB")
    for sp in a.spines.values():
        sp.set_visible(False)
    hi = D["qi"] - b0
    a.add_patch(plt.Rectangle((-0.5, hi - 0.5), 384, 1, fill=False, ec=INK, lw=1.4))
    a.text(390, hi, "← query #159", va="center", fontsize=9, color=INK)
    ax = canvas(fig, (0.6, 0.1, 0.38, 0.6))
    ax.text(50, 96, "enc_q = queue.Queue(maxsize=3)", ha="center", fontsize=10.5, family=MONO, color=INK)
    for i in range(3):
        box(ax, 8 + i * 22, 64, 18, 22, f"batch\nB{i + 1}", fc=BLUE if i < 2 else NEUTRAL,
            tc="#ffffff" if i < 2 else MUTED, fs=10.5, weight="bold")
    ax.text(50, 56, "full queue → encoder blocks (bounded memory)", ha="center", fontsize=9.5, color=INK2)
    arrow(ax, 50, 50, 50, 36)
    box(ax, 15, 10, 70, 24, "Stage 2: rank 0 broadcasts Q\nto the shard ranks", fc=NEUTRAL, fs=10.5)
    save(fig, "stage1_encode_5_micro_batch.png")


# ---------------------------------------------------------------- stage 2 ----------

def s2_partition(D):
    fig = new_fig(2, 1, "Partition: document id mod 4 picks the shard",
                  "hash_partition() is a pure function of the id, so every build and every machine agrees on where a "
                  "document lives, and\ncontiguous ids give shards that differ in size by at most one.")
    ax = canvas(fig, (0.04, 0.08, 0.56, 0.64))
    cols, rows = 12, 6
    cw, ch = 100 / cols, 88 / rows
    for i in range(cols * rows):
        r, c = divmod(i, cols)
        s = i % S
        box(ax, c * cw + 0.4, 88 - (r + 1) * ch + 0.6, cw - 0.8, ch - 1.2, str(i), fc=SHARD[s],
            tc=label_ink(SHARD[s]), fs=10, family=MONO, radius=0.8)
    ax.text(0, 95, "Document ids 0 – 71 (of 5,183), coloured by shard", fontsize=11, weight="bold", color=INK)
    a = fig.add_axes((0.67, 0.12, 0.3, 0.56))
    sizes = [len(x) for x in D["shard_ids"]]
    a.bar(range(S), sizes, color=SHARD, width=0.6)
    for s, n in enumerate(sizes):
        a.text(s, n + 20, f"{n:,}", ha="center", fontsize=10.5, color=INK)
    a.set_xticks(range(S), [f"shard {s}" for s in range(S)])
    a.set_ylim(0, 1500)
    a.set_title("Documents per shard")
    tidy(a)
    save(fig, "stage2_search_1_partition.png")


def s2_broadcast(D):
    fig = new_fig(2, 2, "Fan-out: rank 0 broadcasts the batch to one MPI rank per shard",
                  "mpirun -np 5: rank 0 is the coordinator, ranks 1–4 each load one shard index. Per batch, rank 0 calls "
                  "comm.bcast(nq) and\ncomm.bcast(Q); every shard searches the same 16 queries over its own documents "
                  "(same algorithm, different data).")
    ax = canvas(fig)
    box(ax, 0, 30, 24, 40, "rank 0\ncoordinator\n\nencode · merge · rerank", fc=INK2, tc="#ffffff", fs=11, weight="bold")
    for s in range(S):
        y = 80 - s * 24
        box(ax, 70, y, 30, 18, f"rank {s + 1}   shard_000{s}\nIVF-Flat · {len(D['shard_ids'][s]):,} vectors · {D['nlist']} cells",
            fc=SHARD[s], tc=label_ink(SHARD[s]), fs=10.5, weight="bold")
        arrow(ax, 25, 52, 69, y + 11, color=SHARD[s], rad=0.0)
        arrow(ax, 69, y + 6, 25, 46, color=GRAY, rad=0.0, lw=1.0)
    ax.text(47, 96, "comm.bcast(Q)  →  16 × 384 float32", ha="center", fontsize=10.5, color=INK, family=MONO)
    ax.text(47, 2, "←  comm.gather()  per shard: 16 × 50 (id, score) pairs", ha="center", fontsize=10.5,
            color=INK2, family=MONO)
    save(fig, "stage2_search_2_broadcast.png")


def s2_ivf_probe(D):
    s = D["s_rel"]
    X = D["shard_vecs"][s]
    C, q = D["centroids"], D["q"]
    mu = X.mean(0)
    _, _, Vt = np.linalg.svd(X - mu, full_matrices=False)
    P = Vt[:2].T
    x2, c2, q2 = (X - mu) @ P, (C - mu) @ P, (q - mu) @ P
    probed = set(D["probed"].tolist())
    in_probe, scanned = D["in_probe"], D["scanned"]
    fig = new_fig(2, 3, f"Inside one shard: IVF scans only the {D['nprobe']} nearest of {D['nlist']} cells",
                  f"The query is scored against the {D['nlist']} centroids; the {D['nprobe']} best cells are opened and "
                  f"their vectors scored exactly. On shard {s} that is\n{scanned:,} of {len(X):,} vectors "
                  f"({scanned / len(X):.0%}). Left: a 2-D PCA projection, so cells that are compact in 384-d overlap here.")
    a = fig.add_axes((0.05, 0.17, 0.5, 0.56))
    a.scatter(x2[~in_probe, 0], x2[~in_probe, 1], s=9, color=GRAY, lw=0, label="not scanned")
    a.scatter(x2[in_probe, 0], x2[in_probe, 1], s=9, color=BLUE, lw=0, label="scanned (probed cell)")
    pm = np.array([i in probed for i in range(len(C))])
    a.scatter(c2[pm, 0], c2[pm, 1], s=70, marker="X", color=BLUE_DARK, ec=SURFACE, lw=1, label="probed centroid")
    a.scatter(c2[~pm, 0], c2[~pm, 1], s=70, marker="X", color=MUTED, ec=SURFACE, lw=1, label="other centroid")
    a.scatter([q2[0]], [q2[1]], s=260, marker="*", color=ORANGE, ec=SURFACE, lw=1.2, label="query", zorder=5)
    r = np.where(D["shard_ids"][s] == D["rel"])[0][0]
    a.scatter([x2[r, 0]], [x2[r, 1]], s=120, facecolor="none", ec=INK, lw=1.6, zorder=6,
              label=f"relevant doc {D['rel']}")
    a.set_xticks([])
    a.set_yticks([])
    a.set_ylabel("PC 2")
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.02), fontsize=9, ncols=3, markerscale=1)
    b = fig.add_axes((0.63, 0.14, 0.34, 0.56))
    order = np.argsort(-D["cent_scores"])
    vals = D["cent_scores"][order]
    b.bar(np.arange(len(vals)), vals, color=[BLUE if i < D["nprobe"] else GRAY for i in range(len(vals))], width=0.75)
    b.axvline(D["nprobe"] - 0.5, color=INK2, lw=1)
    b.text(D["nprobe"] - 1, vals.max() * 1.02, "nprobe = 16  ", ha="right", fontsize=10, color=INK)
    b.set_xlabel(f"Cells, ranked by query · centroid ({D['nlist']} in this shard)")
    b.set_ylabel("query · centroid")
    b.set_xticks([])
    b.set_title("Coarse step: pick the cells")
    tidy(b)
    save(fig, "stage2_search_3_ivf_probe.png")


def s2_openmp(D):
    fig = new_fig(2, 4, "Inside one rank: OpenMP threads split the batch's queries",
                  "batch_search_topk() hands FAISS the whole (nq, 384) matrix in one call, and FAISS's OpenMP loop "
                  "gives each thread a share\nof the queries (shown: 4 threads). MPI ranks × OpenMP threads = processing "
                  "elements; on the M4, 2 ranks × 5 threads reaches 5.15×.")
    ax = canvas(fig)
    ax.text(10, 97, "Q (16 × 384)", ha="center", fontsize=10.5, weight="bold", color=INK)
    t = 4
    per = BATCH // t
    rh = 86 / BATCH
    for i in range(BATCH):
        th = i // per
        box(ax, 2, 92 - (i + 1) * rh, 16, rh - 0.6, f"q{i}", fc=THREAD[th], tc="#ffffff", fs=8.5, radius=0.4)
    for th in range(t):
        yc = 92 - (th * per + per / 2) * rh
        arrow(ax, 19, yc, 33, yc, color=THREAD[th])
        box(ax, 34, yc - 8, 28, 16, f"OpenMP thread {th}\nprobe 16 cells, scan,\nkeep top-50",
            fc=SURFACE, ec=THREAD[th], fs=9.5)
        arrow(ax, 63, yc, 74, 50, color=THREAD[th], lw=1.0)
    box(ax, 75, 38, 24, 24, "results\nids, scores\n(16 × 50)", fc=NEUTRAL, fs=10.5, weight="bold")
    ax.text(87, 30, "→ comm.gather() to rank 0", ha="center", fontsize=9.5, color=INK2)
    ax.text(87, 12, "faiss.omp_set_num_threads(t)\n= --omp-threads", ha="center", fontsize=9.5,
            color=INK2, family=MONO)
    save(fig, "stage2_search_4_openmp.png")


def s2_gather(D):
    qi = D["qi"]
    thr = float(D["merged"].scores[-1])
    fig = new_fig(2, 5, "Gather: each shard returns its own top-50, scores descending",
                  f"For query #{QUERY_ID}, rank 0 receives 4 × 50 = 200 (id, score) candidates. Only those above the "
                  "line, the 10th-best score over all\nshards, survive the merge. A document below rank 10 in its own "
                  "shard can never make the global top-10 (Stage 3, image 5).")
    a = fig.add_axes((0.08, 0.13, 0.78, 0.59))
    x = np.arange(1, M + 1)
    ends = spread([D["res"][s][0][qi][-1] for s in range(S)], 0.0065)
    for s in range(S):
        sc = D["res"][s][0][qi]
        a.plot(x, sc, color=SHARD[s], lw=2)
        above = sc >= thr
        a.plot(x[above], sc[above], "o", color=SHARD[s], ms=8, mec=SURFACE, mew=2)
        a.text(M + 0.8, ends[s], f"shard {s}", va="center", fontsize=10, color=INK)
    a.axhline(thr, color=INK2, lw=1)
    a.text(M, thr + 0.006, f"global 10th-best = {thr:.3f}", ha="right", fontsize=9.5, color=INK2)
    a.set_xlabel("Rank within the shard's own list (1 … M = 50)")
    a.set_ylabel("Inner product (cosine)")
    a.set_xlim(0, M + 5)
    tidy(a)
    save(fig, "stage2_search_5_gather.png")


# ---------------------------------------------------------------- stage 3 ----------

def s3_pool(D):
    qi = D["qi"]
    top = set(D["merged"].ids.tolist())
    fig = new_fig(3, 1, "The merge sees 200 candidates from four separate rankings",
                  "Each shard's scores are only comparable because every index uses the same encoder and inner "
                  "product. The merge keeps the\n10 highest scores over the whole pool, whichever shard they came from.")
    a = fig.add_axes((0.11, 0.12, 0.84, 0.58))
    rng = np.random.default_rng(0)
    for s in range(S):
        sc, ids = D["res"][s][0][qi], D["res"][s][1][qi]
        keep = np.array([d in top for d in ids])
        y = s + rng.uniform(-0.18, 0.18, len(sc))
        a.scatter(sc[~keep], y[~keep], s=22, color=GRAY, lw=0)
        a.scatter(sc[keep], y[keep], s=60, color=SHARD[s], ec=SURFACE, lw=1.2)
        a.text(sc[keep].max() + 0.004 if keep.any() else sc.max(), s, f" {keep.sum()} kept", va="center", fontsize=10, color=INK)
    a.axvline(float(D["merged"].scores[-1]), color=INK2, lw=1)
    a.set_yticks(range(S), [f"shard {s}" for s in range(S)])
    a.invert_yaxis()
    a.set_xlabel("Score (inner product)   ·   grey = dropped by the merge")
    tidy(a, "x")
    save(fig, "stage3_merge_1_candidate_pool.png")


def s3_heap_trace(D):
    tr = D["trace"]
    fig = new_fig(3, 2, "A size-10 min-heap keeps the running top-10",
                  "merge_topk() walks the lists shard by shard. The heap's root is the weakest of the 10 kept, so a "
                  "candidate only gets in by beating\nit (heapreplace); everything else is one comparison and done. "
                  "The line is that admission threshold.")
    a = fig.add_axes((0.08, 0.11, 0.86, 0.6))
    x = np.arange(len(tr))
    sc = np.array([t[2] for t in tr])
    acts = np.array([t[4] for t in tr])
    for s in range(S):
        a.axvspan(s * M - 0.5, (s + 1) * M - 0.5, color=NEUTRAL if s % 2 == 0 else SURFACE, lw=0)
        a.text(s * M + M / 2, sc.max() + 0.02, f"shard {s}", ha="center", fontsize=10, color=INK2)
    rej = acts == "reject"
    a.scatter(x[rej], sc[rej], s=14, color=GRAY, lw=0, label=f"rejected ({rej.sum()})")
    pu = acts == "push"
    a.scatter(x[pu], sc[pu], s=34, color=BLUE, lw=0, label=f"push, heap not yet full ({pu.sum()})")
    rp = acts == "replace"
    a.scatter(x[rp], sc[rp], s=46, color=ORANGE, ec=SURFACE, lw=1, label=f"heapreplace, beats the root ({rp.sum()})")
    th = [t[6] if t[6] is not None else np.nan for t in tr]
    a.step(x, th, where="post", color=INK, lw=1.6, label="heap root = current 10th-best")
    a.set_xlabel("Candidates in processing order (4 shards × 50)")
    a.set_ylabel("Score")
    a.set_xlim(-1, len(tr))
    a.set_ylim(sc.min() - 0.02, sc.max() + 0.05)
    a.legend(loc="lower left", fontsize=9.5, ncols=2)
    tidy(a)
    save(fig, "stage3_merge_2_heap_trace.png")


def s3_heap_tree(D):
    heap = D["heap"]
    fig = new_fig(3, 3, "The final heap: the root is the 10th-best score",
                  "heapq stores the heap as a list where node i's children sit at 2i+1 and 2i+2, and every parent is "
                  "≤ its children. Sorting the 10\nsurvivors once at the end gives the merged top-10 in O(k log k). "
                  "Colour = shard the document came from.")
    ax = canvas(fig)
    pos = {}
    for i in range(len(heap)):
        lvl = int(math.log2(i + 1))
        idx = i - (2 ** lvl - 1)
        n_lvl = 2 ** lvl
        pos[i] = ((idx + 0.5) * 100 / n_lvl, 88 - lvl * 26)
    for i in range(len(heap)):
        for c in (2 * i + 1, 2 * i + 2):
            if c < len(heap):
                ax.plot([pos[i][0], pos[c][0]], [pos[i][1], pos[c][1]], color=AXIS, lw=1.2, zorder=0)
    for i, (sc, did) in enumerate(heap):
        x, y = pos[i]
        s = did % S
        box(ax, x - 6, y - 6.5, 12, 13, f"doc {did}\n{sc:.3f}", fc=SHARD[s], tc=label_ink(SHARD[s]), fs=9.5, weight="bold")
        ax.text(x, y + 8, f"[{i}]", ha="center", fontsize=8.5, color=MUTED, family=MONO)
    ax.annotate("root = heap[0]: the admission threshold", xy=(pos[0][0] + 6.5, pos[0][1]), xytext=(66, 92),
                fontsize=10, color=INK, arrowprops=dict(arrowstyle="-", color=MUTED, lw=1))
    for s in range(S):
        box(ax, 0, 88 - s * 7, 3, 5, "", fc=SHARD[s])
        ax.text(4, 90.5 - s * 7, f"shard {s}", va="center", fontsize=10, color=INK2)
    save(fig, "stage3_merge_3_heap_tree.png")


def s3_parallel(D):
    fig = new_fig(3, 4, "Two-level merge: threads reduce chunks, then one final merge",
                  "parallel_merge_topk() splits the S lists into T chunks, merges each chunk to a local top-10 on its own "
                  "thread, then merges the T partials.\nTop-k is associative, so the result is identical for every T. "
                  "Shown with T = 2 on the real lists of query #159.")
    ax = canvas(fig)
    for s in range(S):
        y = 80 - s * 22
        ids = D["cands"][s].ids[:4].tolist()
        box(ax, 0, y, 20, 15, f"shard {s} top-50\n{', '.join(map(str, ids))}, …", fc=SHARD[s],
            tc=label_ink(SHARD[s]), fs=9, weight="bold")
    for t, part in enumerate(D["partials"]):
        y = 64 - t * 44
        box(ax, 32, y, 26, 26, "", fc=SURFACE, ec=THREAD[t + 1])
        ax.text(45, y + 21, f"thread {t}: merge_topk", ha="center", fontsize=10, weight="bold", color=INK)
        ax.text(45, y + 10, "\n".join(textwrap.wrap(", ".join(map(str, part.ids.tolist())), 26)),
                ha="center", va="center", fontsize=8.5, family=MONO, color=INK2)
        for s in (2 * t, 2 * t + 1):
            arrow(ax, 20.5, 87.5 - s * 22, 31.5, y + 13, color=SHARD[s], lw=1.1)
        arrow(ax, 58.5, y + 13, 69.5, 50, color=MUTED)
    box(ax, 70, 30, 29, 40, "", fc=NEUTRAL)
    ax.text(84.5, 64, "final merge_topk", ha="center", fontsize=10.5, weight="bold", color=INK)
    ax.text(84.5, 47, "\n".join(textwrap.wrap(", ".join(map(str, D["merged"].ids.tolist())), 22)),
            ha="center", va="center", fontsize=9, family=MONO, color=INK)
    ax.text(50, 0, "Cost: O(S·M log k) sequential  →  O((S/T)·M log k + T log k).  With T ≥ S the code falls back to "
            "one sequential merge, and the heap loops hold the GIL,\nso the threads interleave rather than run in "
            "parallel. merge_topk_batch() (one vectorized sort per batch) avoids both.",
            ha="center", va="bottom", fontsize=9.5, color=INK2, linespacing=1.5)
    save(fig, "stage3_merge_4_two_level.png")


def s3_result(D):
    mg = D["merged"]
    exact = set(D["exact_q"].tolist())
    fig = new_fig(3, 5, "Result: the global top-10, and why each shard only needs top-k",
                  f"Left: the merged top-10 for query #{QUERY_ID}; {len(exact & set(mg.ids.tolist()))} of 10 match exact "
                  "search over all 5,183 vectors. Right: recall@10 against exact search over all 300\nqueries as the "
                  "per-shard budget M grows. A global top-10 document is always in its own shard's top-10, so recall "
                  "stops rising at M = k.")
    a = fig.add_axes((0.06, 0.13, 0.38, 0.57))
    y = np.arange(K)
    a.scatter(mg.scores, y, s=90, color=[SHARD[d % S] for d in mg.ids], ec=SURFACE, lw=1.5, zorder=3)
    for i, (d, sc) in enumerate(zip(mg.ids, mg.scores, strict=False)):
        a.text(sc + 0.002, i, f"  doc {d}" + ("  ✓ exact" if d in exact else ""), va="center", fontsize=9.5, color=INK)
    a.set_yticks(y, [str(i + 1) for i in y])
    a.invert_yaxis()
    a.set_xlim(mg.scores.min() - 0.006, mg.scores.max() + 0.02)
    a.set_xlabel("Score   ·   colour = source shard")
    a.set_title("Merged top-10")
    tidy(a, "x")
    b = fig.add_axes((0.56, 0.13, 0.4, 0.55))
    r = D["recall_by_m"]
    m = np.arange(1, M + 1)
    b.plot(m, r, color=BLUE, lw=2)
    b.plot([K], [r[K - 1]], "o", color=BLUE, ms=8, mec=SURFACE, mew=2)
    b.annotate(f"M = k = 10: {r[K - 1]:.3f}", (K, r[K - 1]), xytext=(14, -26), textcoords="offset points",
               fontsize=10, color=INK)
    b.plot([M], [r[-1]], "o", color=BLUE, ms=8, mec=SURFACE, mew=2)
    b.annotate(f"M = 50 (default): {r[-1]:.3f}", (M, r[-1]), xytext=(-8, -26), textcoords="offset points",
               ha="right", fontsize=10, color=INK)
    b.set_xlabel("Per-shard candidates M")
    b.set_ylabel("Recall@10 vs exact")
    b.set_ylim(0, 1.05)
    b.set_title("Recall stops at M = k")
    b.text(M, 0.06, "The remaining gap is IVF's\n(nprobe = 16), not the merge's.", ha="right", fontsize=9.5, color=INK2)
    tidy(b, "both")
    save(fig, "stage3_merge_5_result.png")


# ---------------------------------------------------------------- stage 4 ----------

def s4_tokens(D):
    toks = D["q_tokens"]
    qset = set(toks)
    text = D["texts"][D["rel"]]
    fig = new_fig(4, 1, "BM25 works on words, not vectors",
                  "Query and documents are lower-cased and split on \\w+ (no stemming, no stop list). BM25 then only "
                  "asks which query words a\ndocument contains, how often, and how long the document is. Shown: the "
                  f"relevant document {D['rel']}, matches highlighted.")
    ax = canvas(fig)
    ax.text(0, 95, "query tokens", fontsize=10, color=MUTED, va="center")
    x = 12
    for t in toks:
        w = 1.3 + len(t) * 1.05
        box(ax, x, 90, w, 9, t, fc=BLUE, tc="#ffffff", fs=10.5, family=MONO, weight="bold")
        x += w + 1.2
    lines = textwrap.wrap(text, 118)[:8]
    char_w = 0.602 * 10.5 / (0.92 * FIG_W * 72) * 100  # Menlo advance is 0.602 em
    for li, line in enumerate(lines):
        y = 76 - li * 8.6
        col = 0
        for word in line.split(" "):
            core = [w for w in _tokenize(word)]
            hit = any(c in qset for c in core)
            ax.text(col * char_w, y, word, fontsize=10.5, family=MONO, va="center",
                    color=INK if hit else INK2, weight="bold" if hit else "normal",
                    bbox=dict(boxstyle="round,pad=0.15", fc="#cde2fb", ec="none") if hit else None)
            col += len(word) + 1
    if len(textwrap.wrap(text, 118)) > 8:
        ax.text(0, 76 - 8 * 8.6, "…", fontsize=11, color=MUTED, va="center")
    save(fig, "stage4_bm25_1_tokens.png")


def s4_idf(D):
    toks = list(dict.fromkeys(D["q_tokens"]))
    idf, df = D["idf"], D["df"]
    order = sorted(toks, key=lambda t: idf[t])
    fig = new_fig(4, 2, "IDF: rare words carry the weight",
                  f"idf(t) = ln( (N − df + 0.5) / (df + 0.5) + 1 ), with N = {D['N']:,} documents and df the number of "
                  "documents containing t (the Lucene form,\nwhich never goes negative). “have” and “no” are everywhere and "
                  "count for little; “macrolides” is nearly unique.")
    a = fig.add_axes((0.17, 0.1, 0.7, 0.62))
    y = np.arange(len(order))  # x axis is idf; the title says so
    vals = [idf[t] for t in order]
    a.barh(y, vals, color=BLUE, height=0.6)
    for yi, t in zip(y, order, strict=False):
        a.text(idf[t] + 0.08, yi, f"{idf[t]:.2f}   (df = {df[t]:,})", va="center", fontsize=10, color=INK)
    a.set_yticks(y, order, family=MONO, fontsize=11)
    a.set_xlim(0, max(vals) * 1.3)
    tidy(a, "x")
    save(fig, "stage4_bm25_2_idf.png")


def s4_saturation(D):
    k1, b, avgdl = 1.5, 0.75, D["avgdl"]
    fig = new_fig(4, 3, "Term frequency saturates, and long documents pay a penalty",
                  "Each matched term adds idf · f·(k1+1) / (f + k1·(1 − b + b·|d|/avgdl)), with k1 = 1.5, b = 0.75. The "
                  "10th repeat adds far less than the first,\nand the same count is worth less in a longer document. "
                  f"Curves for idf = 1; avgdl = {avgdl:.0f} tokens on scifact.")
    a = fig.add_axes((0.08, 0.13, 0.72, 0.59))
    f = np.linspace(0, 12, 300)
    series = [("half-length doc", 0.5 * avgdl, SHARD[0]), ("average-length doc", avgdl, SHARD[1]),
              ("double-length doc", 2 * avgdl, SHARD[2])]
    curves = [f * (k1 + 1) / (f + k1 * (1 - b + b * dl / avgdl)) for _, dl, _ in series]
    ends = spread([c[-1] for c in curves], 0.2)
    for (label, dl, col), yv, ye in zip(series, curves, ends, strict=False):
        a.plot(f, yv, color=col, lw=2)
        a.text(12.2, ye, f"{label}, |d| = {dl:.0f}", va="center", fontsize=9.5, color=INK)
    a.axhline(k1 + 1, color=INK2, lw=1)
    a.text(0.2, k1 + 1 + 0.05, "ceiling: k1 + 1 = 2.5", fontsize=9.5, color=INK2)
    a.set_xlabel("Times the term occurs in the document, f")
    a.set_ylabel("Contribution to the score")
    a.set_xlim(0, 17.5)
    a.set_xticks(range(0, 13, 2))
    a.set_ylim(0, 2.8)
    tidy(a, "both")
    save(fig, "stage4_bm25_3_saturation.png")


def s4_matrix(D):
    C = D["contrib"]
    toks = D["q_tokens"]
    ids = D["merged"].ids.tolist()
    fig = new_fig(4, 4, "Scoring the 10 merged candidates term by term",
                  "Each cell is one query term's contribution to one candidate; a row's sum is its BM25 score. Only "
                  "the merged top-10 are scored,\nso this stage costs 10 small dictionary walks per query, not a pass over "
                  "the corpus.")
    a = fig.add_axes((0.16, 0.16, 0.59, 0.55))
    a.imshow(C, aspect="auto", cmap=SEQ, vmin=0, vmax=C.max())
    for r in range(C.shape[0]):
        for c in range(C.shape[1]):
            if C[r, c] > 0:
                a.text(c, r, f"{C[r, c]:.1f}", ha="center", va="center", fontsize=9,
                       color="#ffffff" if C[r, c] > C.max() * 0.55 else INK)
    a.set_xticks(range(len(toks)), toks, rotation=30, ha="right", family=MONO, fontsize=10)
    a.set_yticks(range(K), [f"{i + 1}. doc {d}" + ("  (relevant)" if d == D["rel"] else "") for i, d in enumerate(ids)],
                 fontsize=9.5)
    a.tick_params(length=0)
    a.set_title("Dense rank from the merge  ×  query term", fontsize=11)
    for sp in a.spines.values():
        sp.set_visible(False)
    b = fig.add_axes((0.79, 0.16, 0.16, 0.55))
    tot = C.sum(1)
    b.barh(np.arange(K), tot, color=[ORANGE if d == D["rel"] else BLUE for d in ids], height=0.6)
    for i, v in enumerate(tot):
        b.text(v + 0.2, i, f"{v:.1f}", va="center", fontsize=9.5, color=INK)
    b.set_ylim(K - 0.5, -0.5)
    b.set_yticks([])
    b.set_xlim(0, tot.max() * 1.35)
    b.set_title("BM25 score", fontsize=11)
    tidy(b, "x")
    save(fig, "stage4_bm25_4_score_matrix.png")


def s4_rerank(D):
    dense = D["merged"].ids.tolist()
    bm = D["reranked"]
    fig = new_fig(4, 5, "Rerank: the same 10 documents, reordered by BM25",
                  f"Stage 4 changes the order, not the set: the relevant document moves from rank "
                  f"{dense.index(D['rel']) + 1} to {bm.index(D['rel']) + 1}. This query was chosen to show a reorder. Over "
                  f"all 300\nqueries MRR@10 goes {D['mrr_dense']:.3f} → {D['mrr_bm']:.3f}; where a relevant document is in "
                  f"the top-10, BM25 moves it up {D['better']}×, down {D['worse']}×, and leaves it {D['same']}×.")
    a = fig.add_axes((0.2, 0.15, 0.6, 0.59))
    for d in dense:
        r0, r1 = dense.index(d) + 1, bm.index(d) + 1
        rel = d == D["rel"]
        col = ORANGE if rel else GRAY
        a.plot([0, 1], [r0, r1], color=col, lw=2.6 if rel else 1.3, zorder=3 if rel else 1)
        a.plot([0, 1], [r0, r1], "o", color=col, ms=8, mec=SURFACE, mew=2, zorder=4)
        a.text(-0.04, r0, f"doc {d}", ha="right", va="center", fontsize=10, color=INK if rel else INK2,
               weight="bold" if rel else "normal")
        a.text(1.04, r1, f"doc {d}", ha="left", va="center", fontsize=10, color=INK if rel else INK2,
               weight="bold" if rel else "normal")
    a.set_ylim(K + 0.6, 0.4)
    a.set_xlim(-0.35, 1.35)
    a.set_xticks([0, 1], ["dense rank\n(Stage 3 merge)", "BM25 rank\n(Stage 4)"], fontsize=11)
    a.set_yticks(range(1, K + 1))
    a.tick_params(length=0)
    for sp in a.spines.values():
        sp.set_visible(False)
    save(fig, "stage4_bm25_5_rerank.png")

# ---------------------------------------------------------------- stage 2b ---------
# Protocol diagrams of the two reply paths in run_bench_mpi.py. The search durations
# are illustrative (one slow shard), not measurements: experiments/E05 specifies the
# recall-vs-p99 sweep, and no result for it is recorded in results/.

P2P_NOTE = "Protocol diagram: durations are illustrative, not measured"
LANES = ["rank 0  coordinator"] + [f"rank {s + 1}  shard {s}" for s in range(S)]
SEARCH_END = [35, 39, 33, 85]  # shard 3 is the straggler
BCAST_END, DEADLINE = 5, 45


def lane_y(i: int) -> float:
    return 82 - i * 16


def tx(t: float) -> float:
    return 22 + t * 0.76


def lanes(ax):
    for i, name in enumerate(LANES):
        y = lane_y(i)
        ax.plot([tx(0), tx(100)], [y, y], color=GRID, lw=1, zorder=0)
        ax.text(0, y, name, va="center", fontsize=10.5, color=INK, weight="bold" if i == 0 else "normal")
    ax.annotate("", xy=(tx(100), 2), xytext=(tx(0), 2), arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1))
    ax.text(tx(100), 4.5, "time", ha="right", fontsize=9.5, color=MUTED)


def bar(ax, i, t0, t1, text, fc, tc="#ffffff", h=8):
    box(ax, tx(t0), lane_y(i) - h / 2, tx(t1) - tx(t0), h, text, fc=fc, tc=tc, fs=9.5, radius=0.6)


def search_bars(ax):
    bar(ax, 0, 0, BCAST_END, "", INK2)
    for s in range(S):
        bar(ax, s + 1, 0, BCAST_END, "", INK2)
        bar(ax, s + 1, BCAST_END + 0.6, SEARCH_END[s], "search", SHARD[s], label_ink(SHARD[s]))
    ax.text(tx(BCAST_END / 2), lane_y(0) + 7, "bcast", ha="center", fontsize=9, color=INK2)


def p2p_overview(D):
    fig = new_fig("2b", 1, "Two ways for rank 0 to collect the shards' replies",
                  "--timeout-s 0 (the default) uses one collective; --timeout-s > 0 switches both sides to point-to-point "
                  "messages so rank 0 can stop waiting.\nThe search, the merge and the stop signal are the same on both "
                  "paths; only how the candidate lists travel back differs.", P2P_NOTE)
    ax = canvas(fig, (0.04, 0.05, 0.92, 0.7))
    cards = [
        ("Collective  ·  comm.gather()", "--timeout-s 0",
         "shard:   comm.gather(batch_results, root=0)\nrank 0:  lists = comm.gather(None, root=0)[1:]",
         ["Every rank of the communicator makes the same call.",
          "Returns on rank 0 once every shard has contributed,\nso the batch waits for the slowest shard.",
          "One call, results ordered by rank, nothing to match."]),
        ("Point-to-point  ·  send / improbe", "--timeout-s > 0",
         "shard:   comm.send((batch_id, results), dest=0, tag=1)\nrank 0:  msg = comm.improbe(source=r, tag=1)\n"
         "         batch, lists = msg.recv()",
         ["Each message is matched by (source, tag) on its own.",
          "Rank 0 polls the waiting shards until a deadline;\na shard that misses it is left out of this batch.",
          "The batch id in the message identifies late replies."]),
    ]
    for c, (title, flag, code, bullets) in enumerate(cards):
        x0 = c * 51
        box(ax, x0, 0, 49, 100, "", fc=NEUTRAL)
        ax.text(x0 + 3, 92, title, fontsize=13, weight="bold", color=INK, va="center")
        box(ax, x0 + 3, 81, 16, 6, flag, fc=BLUE if c else INK2, tc="#ffffff", fs=9.5, family=MONO)
        box(ax, x0 + 3, 52, 43, 25, "", fc=SURFACE)
        ax.text(x0 + 5, 64.5, code, fontsize=8.8, family=MONO, color=INK, va="center", linespacing=1.6)
        for j, line in enumerate(bullets):
            ax.text(x0 + 4, 44 - j * 14, "•", fontsize=10.5, color=INK2, va="top")
            ax.text(x0 + 6, 44 - j * 14, line, fontsize=10.5, color=INK2, va="top", linespacing=1.5)
    save(fig, "stage2b_mpi_1_two_paths.png")


def p2p_collective(D):
    fig = new_fig("2b", 2, "Collective: the batch waits for the slowest shard",
                  "Rank 0 sits inside comm.gather() until all four shards have called it with their results. Three "
                  "shards finish early and idle; the merge\nstarts only when shard 3 is done, so one slow shard sets the "
                  "latency of every query in the batch (full recall, no cap on the wait).", P2P_NOTE)
    ax = canvas(fig, (0.03, 0.05, 0.94, 0.72))
    lanes(ax)
    search_bars(ax)
    end = max(SEARCH_END)
    bar(ax, 0, BCAST_END + 0.6, end, "blocked in comm.gather()", GRAY, INK)
    bar(ax, 0, end + 0.6, 100, "merge + rerank", BLUE_DARK)
    for s in range(S):
        t = SEARCH_END[s]
        ax.annotate("", xy=(tx(t), lane_y(0) - 4.5), xytext=(tx(t), lane_y(s + 1) + 4.5),
                    arrowprops=dict(arrowstyle="-|>", color=SHARD[s], lw=1.3))
        if t < end:
            bar(ax, s + 1, t + 0.6, end, "idle", NEUTRAL, MUTED)
    ax.annotate("returns only after the last\ncontribution (shard 3)", xy=(tx(end), lane_y(0) + 4),
                xytext=(tx(62), lane_y(0) + 10), fontsize=9.5, color=INK, ha="center",
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=1))
    save(fig, "stage2b_mpi_2_collective.png")


def p2p_timeout(D):
    fig = new_fig("2b", 3, "Point-to-point with a deadline: stop waiting, merge what arrived",
                  "_gather_with_timeout() polls each waiting shard with comm.improbe() until start + timeout_s. Shards 0–2 "
                  "reply in time; shard 3 does not,\nso its entry is None and the batch merges 3 of 4 lists. Recall can "
                  "drop (shard 3's documents are missing), but the wait is capped.", P2P_NOTE)
    ax = canvas(fig, (0.03, 0.05, 0.94, 0.72))
    lanes(ax)
    search_bars(ax)
    bar(ax, 0, BCAST_END + 0.6, DEADLINE, "improbe loop", GRAY, INK)
    bar(ax, 0, DEADLINE + 0.6, 60, "merge 3 of 4", BLUE_DARK)
    ax.plot([tx(DEADLINE)] * 2, [lane_y(S) - 6, lane_y(0) + 8], color=ORANGE, lw=1.8)
    ax.text(tx(DEADLINE), lane_y(0) + 9.5, "deadline", ha="center", fontsize=10, color=INK, weight="bold")
    for s in range(S):
        t = SEARCH_END[s]
        late = t > DEADLINE
        ax.annotate("", xy=(tx(t), lane_y(0) - 4.5), xytext=(tx(t), lane_y(s + 1) + 4.5),
                    arrowprops=dict(arrowstyle="-|>", color=GRAY if late else SHARD[s], lw=1.3))
    ax.text(tx(SEARCH_END[3]) - 1.5, lane_y(2), "shard 3's send() for batch 0\narrives after the deadline:\n"
            "received and dropped in a\nlater round (image 4)", fontsize=9.5, color=INK2, va="center", ha="right")
    box(ax, tx(62), lane_y(0) - 4, tx(98) - tx(62), 8, "results[rank 4] = None   owed[4] += 1",
        fc=SURFACE, ec=ORANGE, fs=9.5, family=MONO)
    save(fig, "stage2b_mpi_3_deadline.png")


def envelope(ax, x, y, text, fc, tc=INK, w=17, h=11):
    box(ax, x, y, w, h, text, fc=fc, tc=tc, fs=9.5, family=MONO, radius=0.8)


def p2p_late(D):
    fig = new_fig("2b", 4, "A late reply is recognised by its batch id and dropped",
                  "MPI never reorders messages from one sender on one tag, so shard 3's late reply to batch 0 arrives "
                  "ahead of its reply to batch 1. While\ncollecting batch 1, rank 0 reads the batch id, drops the stale "
                  "reply and decrements owed[4]; the next message is the one it wants.", P2P_NOTE)
    ax = canvas(fig, (0.03, 0.05, 0.94, 0.72))
    ax.text(0, 93, "rank 4 (shard 3)  →  rank 0,  tag = 1:  messages in send order", fontsize=11, weight="bold", color=INK)
    box(ax, 0, 62, 13, 20, "rank 4\nshard 3", fc=SHARD[3], tc=label_ink(SHARD[3]), fs=10.5, weight="bold")
    box(ax, 87, 62, 13, 20, "rank 0", fc=INK2, tc="#ffffff", fs=10.5, weight="bold")
    ax.add_patch(FancyBboxPatch((15, 64), 70, 16, boxstyle="round,pad=0,rounding_size=1.5", fc=NEUTRAL, ec="none"))
    envelope(ax, 44, 66.5, "(batch 1, lists)", "#ffffff")
    envelope(ax, 64, 66.5, "(batch 0, lists)", "#ffffff")
    ax.annotate("", xy=(86.5, 72), xytext=(82, 72), arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.4))
    ax.text(73, 60, "arrives first", ha="center", fontsize=9.5, color=INK2)
    steps = [("1", "msg = comm.improbe(source=4, tag=1)", "a message is waiting"),
             ("2", "reply_batch, data = msg.recv()  →  reply_batch = 0", "sized from the message"),
             ("3", "0 ≠ batch_id (1)  →  drop it,  owed[4] -= 1", "stale: batch 0 merged without it"),
             ("4", "improbe again  →  (batch 1, lists)  →  results[4] = data", "accepted for batch 1")]
    for j, (n, code, note) in enumerate(steps):
        y = 44 - j * 11
        box(ax, 0, y - 4, 4, 8, n, fc=BLUE, tc="#ffffff", fs=10, weight="bold")
        ax.text(6, y, code, fontsize=10, family=MONO, color=INK, va="center")
        ax.text(70, y, note, fontsize=10, color=INK2, va="center")
    save(fig, "stage2b_mpi_4_late_reply.png")


def p2p_rules(D):
    fig = new_fig("2b", 5, "Three rules that keep the point-to-point path correct",
                  "Each rule is enforced in run_bench_mpi.py. Breaking the first is a bug that a single-host test can "
                  "hide; the other two keep receives\ncorrectly sized and let every rank reach shutdown.", P2P_NOTE)
    ax = canvas(fig, (0.04, 0.05, 0.92, 0.7))
    batch_bytes = 64 * M * (8 + 4)
    panels = [
        ("1  Never mix the two paths",
         "If a shard calls gather() while rank 0\nreceives point-to-point, the collective\nhas no matching call "
         "on rank 0.\n\nMPI leaves that undefined: one host may\nbuffer it and finish, another deadlocks.\n"
         "So with a timeout, both sides use\nsend / improbe only."),
        ("2  Matched probe, not irecv",
         f"mpi4py's irecv() posts a fixed 32 KiB\nbuffer. A 64-query batch at M = 50\ncarries 64 × 50 × (8 + 4) B "
         f"=\n{batch_bytes:,} B of ids and scores alone.\n\nimprobe() + Message.recv() size each\nreceive from the "
         "message, and leave\nnothing pending to cancel."),
        ("3  Drain, then stop",
         "Replies still owed are received and\ndropped by _drain_late_replies()\nbefore bcast(0), or a late shard "
         "stays\nblocked in send() and never exits.\n\nAll ranks then call one final gather()\nso the collective "
         "sequences match.\nNot handled: a crashed shard."),
    ]
    for c, (title, body) in enumerate(panels):
        x0 = c * 34
        box(ax, x0, 22, 32, 78, "", fc=NEUTRAL)
        ax.text(x0 + 2.5, 91, title, fontsize=12, weight="bold", color=INK, va="center")
        ax.text(x0 + 2.5, 82, body, fontsize=10.5, color=INK2, va="top", linespacing=1.55)
    save(fig, "stage2b_mpi_5_rules.png")

# ---------------------------------------------------------------- scaling model ----

def sweep_medians() -> dict[str, np.ndarray]:
    """Median retrieval-only QPS per shard count (1, 2, 4) of the repeated shard sweep."""
    runs = collections.defaultdict(list)
    for line in open(ROOT / "results/raw/shard_sweep_repeated.jsonl"):
        r = json.loads(line)
        runs[(r["corpus"], r["shards"])].append(r["qps"])
    return {c: np.array([np.median(runs[(c, s)]) for s in (1, 2, 4)]) for c in ("scifact", "trec_covid")}


def scaling_model(D=None):
    fig = new_fig("model", None, "QPS ≈ S / (α·ln S + β·RTT + γ): what each term means",
                  "Rearranged as S / QPS ≈ α·ln S + β·RTT + γ, the model is linear in its three coefficients, so "
                  "fit_scaling_law() recovers them with ordinary\nleast squares from runs at several shard counts S "
                  "and round-trip times RTT. Ideal scaling (QPS grows in proportion to S) keeps S / QPS constant.",
                  "Data: medians of results/raw/shard_sweep_repeated.jsonl and their committed fits; "
                  "top-right curves are illustrative")
    ax = canvas(fig, (0.04, 0.06, 0.46, 0.69))
    ax.text(50, 94, "S / QPS  ≈  α·ln S  +  β·RTT  +  γ", ha="center", va="center", fontsize=19,
            weight="bold", color=INK)
    terms = [
        ("S / QPS", INK2, "Seconds per query, multiplied by the shard count. If S shards\n"
                          "split the work perfectly, query time falls as 1/S and this stays flat."),
        ("α·ln S", SHARD[0], "Coordination: cost that grows with the shard count. Tree-shaped\n"
                             "broadcast and gather take about log₂ S steps per round."),
        ("β·RTT", SHARD[1], "Network: each query round waits for a coordinator ↔ shard round\n"
                            "trip; β converts milliseconds of RTT into cost per query."),
        ("γ", SHARD[2], "Fixed cost per query that depends on neither S nor the network.\n"
                        "With α = β = 0 the model gives QPS = S / γ, perfect scaling."),
    ]
    for i, (name, col, text) in enumerate(terms):
        y = 70 - i * 20
        box(ax, 0, y, 17, 15, name, fc=col, tc="#ffffff", fs=12, weight="bold")
        ax.text(20, y + 7.5, text, va="center", fontsize=10, color=INK2, linespacing=1.45)

    a = fig.add_axes((0.57, 0.5, 0.36, 0.22))
    S_ = np.linspace(1, 16, 200)
    gamma, alpha, beta_rtt = 1.0, 0.5, 1.0
    curves = [("ideal: S / γ", S_ / gamma, GRAY),
              ("+ coordination α·ln S", S_ / (alpha * np.log(S_) + gamma), SHARD[0]),
              ("+ coordination + network", S_ / (alpha * np.log(S_) + beta_rtt + gamma), SHARD[1])]
    ends = spread([c[1][-1] for c in curves], 0.9)
    for (label, yv, col), ye in zip(curves, ends, strict=True):
        a.plot(S_, yv, color=col, lw=2)
        a.text(16.4, ye, label, va="center", fontsize=9.5, color=INK)
    a.set_xlim(1, 23)
    a.set_xticks([1, 2, 4, 8, 16])
    a.set_xlabel("Shards S")
    a.set_ylabel("QPS × γ")
    a.set_title("How each term bends throughput  (illustrative: α = 0.5γ, β·RTT = γ)", fontsize=10.5)
    tidy(a, "both")

    b = fig.add_axes((0.57, 0.14, 0.17, 0.24))
    med = sweep_medians()
    shards = np.array([1, 2, 4])
    grid = np.linspace(1, 4, 50)
    fits = {}
    # Kept off blue/orange, which the term cards and the curves above use for α and β.
    for corpus, label, col in [("scifact", "scifact", INK2), ("trec_covid", "trec-covid", THREAD[2])]:
        fit = json.loads((ROOT / f"results/processed/shard_sweep_repeated_{corpus}.fit.json").read_text())
        fits[corpus] = fit
        b.plot(grid, (fit["alpha"] * np.log(grid) + fit["gamma"]) * 1000, color=col, lw=1, alpha=0.6)
        y = shards / med[corpus] * 1000
        b.plot(shards, y, "o", color=col, ms=7, mec=SURFACE, mew=1.5)
        b.text(4.25, y[-1], label, va="center", fontsize=9.5, color=INK)
    b.set_xscale("log", base=2)
    b.set_xticks([1, 2, 4], ["1", "2", "4"])
    b.set_xlim(0.85, 9)
    b.set_xlabel("Shards S")
    b.set_ylabel("S / QPS  (ms)")
    b.set_title("Measured: dots; fitted: lines", fontsize=10.5)
    tidy(b, "both")
    def ms(v: float, digits: int) -> str:
        return f"{v * 1e3:.{digits}f}".replace("-", "−")

    sf, tc = fits["scifact"], fits["trec_covid"]
    fig.text(0.79, 0.385,
             f"scifact:  α {ms(sf['alpha'], 2)} ms,  γ {ms(sf['gamma'], 3)} ms,  R² {sf['r2']:.2f}\n"
             f"trec-covid:  α {ms(tc['alpha'], 2)} ms,  γ {ms(tc['gamma'], 2)} ms,  R² {tc['r2']:.2f}\n\n"
             "α dwarfs γ: this driver searches the\nshards in turn, so α prices each extra\n"
             "shard's search, not MPI coordination.\n\n"
             "β cannot be fitted: every run has\nRTT = 0. Experiment E04 adds 50 and\n100 ms runs.",
             fontsize=9.2, color=INK2, va="top", linespacing=1.4)
    save(fig, "scaling_model_formula.png")


def main() -> None:
    scaling_model()
    D = compute()
    for fn in (s0_families, s0_nlist, s0_train_add, s0_pq, s0_idmap,
               s1_tokenize, s1_attention, s1_pool, s1_normalize, s1_batch,
               s2_partition, s2_broadcast, s2_ivf_probe, s2_openmp, s2_gather,
               p2p_overview, p2p_collective, p2p_timeout, p2p_late, p2p_rules,
               s3_pool, s3_heap_trace, s3_heap_tree, s3_parallel, s3_result,
               s4_tokens, s4_idf, s4_saturation, s4_matrix, s4_rerank):
        fn(D)


if __name__ == "__main__":
    main()
