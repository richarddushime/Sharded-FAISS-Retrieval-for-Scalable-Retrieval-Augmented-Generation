"""Step-by-step toy run of the retrieval path, for the dashboard's walkthrough panel.

Replays the steps of notebooks/scalable_RAG_simulation.py (A1-A4 build, C2-C8
answering, D1-D2 generation) for one question, inside the Flask process, and
returns each step's intermediate data as JSON. The search, merge and rerank
calls are the project's own (sharded_faiss); only the encoder is the script's
12-word stand-in.

Differences from the script, all because there is no MPI here:
  * every shard is searched in this process, one after another, instead of by
    its own MPI rank, so there are no per-rank PIDs, OpenMP thread reports or
    MPI wait times (steps B1-B3 are left out);
  * the broadcast and gather steps report the payload sizes the MPI messages
    would carry (pickled, as mpi4py's lower-case calls send them), not timings.

The toy corpus, vocabulary and parameters are read from the script's source with
`ast`, not imported: importing it would initialise MPI inside the web server.
"""
from __future__ import annotations

import ast
import pickle
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import faiss
import numpy as np

from sharded_faiss.config import IndexConfig
from sharded_faiss.index.faiss_factory import build_index
from sharded_faiss.index.search import batch_search_topk
from sharded_faiss.merge.topk import CandidateList, parallel_merge_topk
from sharded_faiss.rerank.bm25 import BM25Index
from sharded_faiss.shard.partition import hash_partition

SIM_SCRIPT = Path(__file__).resolve().parent.parent / "notebooks" / "scalable_RAG_simulation.py"
_SHARED_NAMES = ("VOCAB", "CORPUS", "TOP_K", "LOCAL_TOP_M", "NLIST", "MERGE_THREADS",
                 "PROMPT_TEMPLATE")

MAX_SHARDS = 4  # one --series-N colour per shard in the frontend palette
MAX_QUESTION_CHARS = 200
MAX_QUESTIONS = 6
DEFAULT_QUESTION = "distributed faiss search"

STEPS: list[dict[str, Any]] = [
    {"code": "A1", "part": "A", "title": "Load the documents", "rag_box": 1,
     "who": "Offline builder. Shard workers are idle.",
     "what": "Read every document with its unique id. This collection is the library "
             "the system will search.",
     "real": "scripts/ingest_beir.py writes data/<name>.jsonl, one {id, text} line per "
             "document (scifact: 5,183 documents; trec-covid: 171,332)."},
    {"code": "A2", "part": "A", "title": "Embed every document", "rag_box": 2,
     "who": "Offline builder. Real project: the Apple GPU (MPS) when available.",
     "what": "An encoder turns each text into a unit-length vector, so the inner product "
             "of two vectors is their cosine similarity (1 = same direction, 0 = nothing "
             "in common). Here the vector counts 12 vocabulary words.",
     "real": "Encoder.encode_texts() in src/sharded_faiss/embed/encoder.py: "
             "all-MiniLM-L6-v2, 384 numbers per document."},
    {"code": "A3", "part": "A", "title": "Split the library into shards", "rag_box": None,
     "who": "Offline builder.",
     "what": "Each document goes to shard (id mod S): no lookup table, the same answer on "
             "every run, and shard sizes that differ by at most one.",
     "real": "hash_partition() in src/sharded_faiss/shard/partition.py."},
    {"code": "A4", "part": "A", "title": "Build one IVF index per shard", "rag_box": None,
     "who": "Offline builder, one thread per shard (data parallelism).",
     "what": "k-means groups each shard's documents into cells around centre points, so a "
             "search can open only the cells nearest the question instead of reading "
             "every document (an inverted-file, IVF, index).",
     "real": "faiss_factory.build_index(kind='ivf_flat') with nlist=4096 (clamped to the "
             "shard size) and nprobe=16; here nlist=2 so cell probing stays visible."},
    {"code": "B3", "part": "B", "title": "Processes and threads", "rag_box": None,
     "who": "Every MPI rank reports itself; the operating system picks the cores.",
     "what": "mpiexec starts S+1 separate processes, each with its own memory and PID. "
             "FAISS in each shard worker keeps an OpenMP thread pool, created at its "
             "first search, that splits a batch by whole questions — so at most nq "
             "threads have work.",
     "real": "--omp-threads sets each shard rank's pool (set_faiss_threads). macOS cannot "
             "pin threads to cores, so runs use mpirun --bind-to none "
             "(docs/single_machine_limits.md)."},
    {"code": "C2", "part": "C", "title": "Stage 1 — encode the question", "rag_box": 5,
     "who": "Coordinator (rank 0). Real project: thread 'Enc'.",
     "what": "The question goes through the same encoder as the documents, otherwise the "
             "two could not be compared. Words outside the vocabulary are ignored.",
     "real": "Encoder.encode_texts(batch) in _run_mpi_coordinator(); about 89% of the "
             "time per question on the measured machine."},
    {"code": "C3", "part": "C", "title": "Stage 2a — broadcast to every shard", "rag_box": 6,
     "who": "Coordinator sends, every shard worker receives.",
     "what": "Two broadcasts: the question count (0 would mean stop), then the question "
             "vectors. Only numbers travel — workers never see the question text.",
     "real": "round_trip(): comm.bcast(nq), then comm.bcast(q_vecs) in "
             "scripts/run_bench_mpi.py."},
    {"code": "C4", "part": "C", "title": "Stage 2b — every shard searches its slice",
     "rag_box": None,
     "who": "Shard workers in parallel (MPI data parallelism); OpenMP threads inside each.",
     "what": "Each shard compares the question with its cell centres, opens the nprobe "
             "closest cells, scores the documents inside, and keeps its best m. Documents "
             "in unopened cells are never scored — the speed-up, and why the search is "
             "approximate.",
     "real": "_run_mpi_shard(): batch_search_topk(index, q_vecs, m=50), nprobe=16."},
    {"code": "C5", "part": "C", "title": "Stage 2c — gather the candidates", "rag_box": None,
     "who": "Every shard worker sends, the coordinator receives.",
     "what": "The coordinator waits for every shard, so the slowest shard sets the pace. "
             "With --timeout-s > 0 it stops waiting at a deadline and drops late shards.",
     "real": "comm.gather(batch_results); point-to-point sends tagged with the batch "
             "number when --timeout-s > 0."},
    {"code": "C6", "part": "C", "title": "Stage 3 — merge into one ranking", "rag_box": None,
     "who": "Coordinator. Real project: thread 'Merg'.",
     "what": "S lists of m candidates become one list of the k highest similarities. Each "
             "document lives in exactly one shard, so none can appear twice.",
     "real": "parallel_merge_topk(lists, k=10, merge_threads=4) in "
             "src/sharded_faiss/merge/topk.py."},
    {"code": "C7", "part": "C", "title": "Stage 4 — re-rank by shared words (BM25)",
     "rag_box": None,
     "who": "Coordinator, same thread as the merge.",
     "what": "BM25 scores exact word overlap, weighting rare words up and long documents "
             "down, and re-orders the merged documents. No new document is added.",
     "real": "BM25Index.rerank() in src/sharded_faiss/rerank/bm25.py (k1=1.5, b=0.75)."},
    {"code": "C8", "part": "C", "title": "Check — recall against exact search",
     "rag_box": None,
     "who": "Coordinator, after the clock has stopped (not part of answering).",
     "what": "A brute-force index compares the question with every document. Recall is "
             "the share of its top k that the sharded search also returned.",
     "real": "_recalls_in_order() in run_bench_mpi.py, reported as mean_recall@10."},
    {"code": "C9", "part": "C", "title": "Timing — sequential vs pipelined", "rag_box": None,
     "who": "Coordinator (rank 0).",
     "what": "Each micro-batch's stage times from the run, which did the stages one after "
             "another (--schedule sequential). The pipelined schedule gives the coordinator "
             "three threads (encode | broadcast + search + gather | merge + rerank) working "
             "on different batches at once, so a batch leaves every slowest-stage time. "
             "The pipelined row is computed from the measured stage times.",
     "real": "run_bench_mpi.py --schedule pipelined. The measured speedup on the real "
             "system is under Measured results → Pipeline & encoder."},
    {"code": "D1", "part": "D", "title": "Build the prompt", "rag_box": 7,
     "who": "Application server in a full RAG system; outside this repository.",
     "what": "The retrieved texts are pasted into an instruction for the language model, "
             "tagged with ids so the answer can cite them. Documents with similarity 0 "
             "and BM25 0 are left out.",
     "real": "Not part of this repository: the project stops at the ranked list of C7."},
    {"code": "D2", "part": "D", "title": "Generate the answer (simulated)", "rag_box": 8,
     "who": "A language model; here a stand-in.",
     "what": "The stand-in repeats the two top documents with their citations, showing "
             "what the model would have to work with.",
     "real": "Not part of this repository."},
]

PARTS = {
    "A": "Offline build",
    "B": "Startup (needs mpiexec)",
    "C": "Answering (Stages 1–4)",
    "D": "Generation (beyond the project)",
}


@lru_cache(maxsize=1)
def toy_setup() -> dict[str, Any]:
    """The script's toy constants, parsed from its source without executing it."""
    tree = ast.parse(SIM_SCRIPT.read_text(encoding="utf-8"), filename=str(SIM_SCRIPT))
    found: dict[str, Any] = {}
    for node in tree.body:
        if (isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id in _SHARED_NAMES):
            found[node.targets[0].id] = ast.literal_eval(node.value)
    missing = set(_SHARED_NAMES) - found.keys()
    if missing:
        raise RuntimeError(f"{SIM_SCRIPT.name} no longer defines {sorted(missing)} as literals")
    return found


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def encode(text: str, vocab: list[str]) -> np.ndarray:
    """Unit-length term-frequency vector over vocab; mirrors encode() in the script."""
    tokens = tokenize(text)
    vector = np.array([tokens.count(word) for word in vocab], dtype=np.float32)
    norm = np.linalg.norm(vector)
    if norm > 0:
        vector /= norm
    return vector


def _build_shard_index(vectors: np.ndarray, ids: np.ndarray, nlist: int, nprobe: int):
    """IVF-Flat shard index as the script's build_shard_index() builds it.

    Not faiss_factory.build_index: its nlist clamp gives a few-document shard one
    cell, which would hide the cell probing this walkthrough shows.
    """
    dim = vectors.shape[1]
    nlist = max(1, min(nlist, len(ids)))
    quantizer = faiss.IndexFlat(dim, faiss.METRIC_INNER_PRODUCT)
    ivf = faiss.IndexIVFFlat(quantizer, dim, nlist, faiss.METRIC_INNER_PRODUCT)
    ivf.cp.min_points_per_centroid = 1  # FAISS warns below 39 training points per cell
    ivf.train(vectors)
    ivf.nprobe = min(nprobe, nlist)
    index = faiss.IndexIDMap2(ivf)
    index.add_with_ids(vectors, ids)
    return index


def _cell_members(index) -> list[list[int]]:
    """Global doc ids stored in each cell of an IndexIDMap2-wrapped IVF index."""
    ivf = faiss.extract_index_ivf(index)
    id_map = faiss.vector_to_array(index.id_map)
    members = []
    for cell in range(ivf.nlist):
        size = ivf.invlists.list_size(cell)
        rows = faiss.rev_swig_ptr(ivf.invlists.get_ids(cell), size) if size else []
        members.append([int(id_map[r]) for r in rows])
    return members


def _pickled_size(obj: Any) -> int:
    """Bytes mpi4py's lower-case calls would send for `obj`.

    mpi4py pickles with HIGHEST_PROTOCOL; plain pickle.dumps uses DEFAULT_PROTOCOL,
    which is lower before Python 3.14 and gives larger sizes. MPI.pickle itself is not
    used because importing mpi4py would initialise MPI inside the web server.
    """
    return len(pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL))


def _hits(ids: np.ndarray, scores: np.ndarray) -> list[dict[str, Any]]:
    return [{"id": int(d), "score": float(s)} for d, s in zip(ids, scores, strict=True) if d >= 0]


def split_questions(text: str) -> list[str]:
    """Questions separated by ";" (the script's interactive convention), each trimmed
    and length-capped; the default question when none is given."""
    qs = [q.strip()[:MAX_QUESTION_CHARS] for q in text.split(";") if q.strip()]
    return qs[:MAX_QUESTIONS] or [DEFAULT_QUESTION]


def clean_params(question: str | None, shards: Any, nprobe: Any) -> tuple[str, int, int]:
    """Validated (first question, shards, nprobe); raises ValueError on non-integer input."""
    q = split_questions(question or "")[0]
    n_shards = max(1, min(MAX_SHARDS, int(shards)))
    n_probe = max(1, min(int(toy_setup()["NLIST"]), int(nprobe)))
    return q, n_shards, n_probe


def run_walkthrough(question: str, n_shards: int, nprobe: int) -> dict[str, Any]:
    """Run every walkthrough step for one question; inputs must come from clean_params()."""
    cfg = toy_setup()
    vocab, corpus = cfg["VOCAB"], cfg["CORPUS"]
    top_k, local_m, nlist = cfg["TOP_K"], cfg["LOCAL_TOP_M"], cfg["NLIST"]
    dim = len(vocab)
    doc_text = dict(corpus)

    # Part A: offline build.
    ids = np.array([doc_id for doc_id, _ in corpus], dtype=np.int64)
    vectors = np.stack([encode(text, vocab) for _, text in corpus]).astype(np.float32)
    shard_of = hash_partition(ids, n_shards)
    shard_indexes: list[Any] = []
    shard_build: list[dict[str, Any]] = []
    for s in range(n_shards):
        mask = shard_of == s
        if not mask.any():
            shard_indexes.append(None)
            shard_build.append({"shard": s, "docs": [], "cells": []})
            continue
        index = _build_shard_index(vectors[mask], ids[mask], nlist, nprobe)
        shard_indexes.append(index)
        shard_build.append({"shard": s, "docs": ids[mask].tolist(),
                            "cells": _cell_members(index)})

    # Stage 1: encode.
    q_vecs = encode(question, vocab)[None, :]
    unknown = sorted({w for w in tokenize(question) if w not in vocab})

    # Stage 2: broadcast, per-shard search, gather.
    nq = q_vecs.shape[0]
    bcast_bytes = [_pickled_size(nq), _pickled_size(q_vecs)]
    shard_search: list[dict[str, Any]] = []
    candidate_lists: list[CandidateList] = []
    for s, index in enumerate(shard_indexes):
        if index is None:
            found_ids = np.full(local_m, -1, dtype=np.int64)
            found_scores = np.full(local_m, -np.inf, dtype=np.float32)
            opened: list[int] = []
        else:
            found = batch_search_topk(index, q_vecs, local_m)
            found_ids, found_scores = found.ids[0], found.scores[0]
            ivf = faiss.extract_index_ivf(index)
            opened = [int(c) for c in ivf.quantizer.search(q_vecs, ivf.nprobe)[1][0] if c >= 0]
        reply = [CandidateList(ids=found_ids, scores=found_scores)]
        candidate_lists.append(reply[0])
        shard_search.append({
            "shard": s,
            "opened": opened,
            "hits": _hits(found_ids, found_scores),
            "reply_bytes": _pickled_size(reply),
        })

    # Stages 3-4: merge, BM25 rerank.
    merged = parallel_merge_topk(candidate_lists, top_k, cfg["MERGE_THREADS"])
    merged_hits = _hits(merged.ids, merged.scores)
    shard_lookup = {int(d): int(s) for d, s in zip(ids, shard_of, strict=True)}
    bm25 = BM25Index.build([text for _, text in corpus], ids.tolist())
    order = bm25.rerank(question, merged.ids.tolist(), top_k)
    bm25_scores = {d: sc for sc, d in bm25.score_batch(question, order)}
    dense = {h["id"]: h["score"] for h in merged_hits}
    merge_pos = {h["id"]: p for p, h in enumerate(merged_hits, 1)}
    reranked = [{"id": d, "dense": dense[d], "bm25": bm25_scores[d],
                 "merge_rank": merge_pos[d], "shard": shard_lookup[d]} for d in order]

    # Recall check against brute force. Rows go in shard order, as the script reads
    # them back from the shard folders: FAISS breaks score ties by insertion order,
    # so another order can pick a different (equally correct) exact top-k.
    by_shard = np.argsort(shard_of, kind="stable")
    exact = build_index(IndexConfig(kind="flat", dim=dim, metric="ip"),
                        vectors[by_shard], ids=ids[by_shard])
    exact_scores, exact_ids = exact.search(q_vecs, top_k)
    truth = [int(d) for d in exact_ids[0] if d >= 0]
    found_set = set(order)
    kth = min(dense.values()) if dense else -np.inf
    returned_by_shards = {int(d) for cl in candidate_lists for d in cl.ids if d >= 0}
    misses = []
    for d, sc in zip(exact_ids[0], exact_scores[0], strict=True):
        d = int(d)
        if d < 0 or d in found_set:
            continue
        if np.isclose(sc, kth):
            reason = "tied with a kept document; either is correct"
        elif d not in returned_by_shards:
            reason = (f"shard {shard_lookup[d]} did not return it (its cell was not opened, "
                      f"or it was below that shard's best {local_m})")
        else:
            reason = f"cut at the merge (only the best {top_k} are kept)"
        misses.append({"id": d, "score": float(sc), "reason": reason})
    recall = len(found_set.intersection(truth)) / top_k

    # Part D: prompt and stand-in answer.
    kept = [r["id"] for r in reranked if r["dense"] > 0 or r["bm25"] > 0]
    context = "\n".join(f"[D{d}] {doc_text[d]}" for d in kept)
    prompt = cfg["PROMPT_TEMPLATE"].format(context=context or "(no relevant documents)",
                                          question=question)
    answer = (" ".join(f"{doc_text[d]} [D{d}]." for d in kept[:2]) if kept
              else "The retrieved documents do not answer this question.")

    data = {
        "A1": {"docs": [{"id": d, "text": t} for d, t in corpus]},
        "A2": {"vectors": vectors.round(3).tolist(), "bytes": int(vectors.nbytes)},
        "A3": {"shard_of": shard_of.tolist()},
        "A4": {"shards": shard_build},
        "C2": {"vector": q_vecs[0].round(3).tolist(), "unknown": unknown,
               "all_zero": not bool(q_vecs.any())},
        "C3": {"messages": [
            {"call": "bcast #1", "content": f"nq = {nq}", "bytes": bcast_bytes[0]},
            {"call": "bcast #2", "content": f"{nq}×{dim} float32 question table",
             "bytes": bcast_bytes[1]},
        ], "receivers": n_shards},
        "C4": {"shards": shard_search},
        "C5": {"replies": [{"shard": r["shard"], "bytes": r["reply_bytes"],
                            "hits": len(r["hits"])} for r in shard_search]},
        "C6": {"candidates": sum(len(r["hits"]) for r in shard_search),
               "merged": [dict(h, shard=shard_lookup[h["id"]]) for h in merged_hits]},
        "C7": {"rows": reranked},
        "C8": {"truth": truth, "found": order, "recall": recall, "misses": misses},
        "D1": {"prompt": prompt, "kept": kept,
               "dropped": [d for d in order if d not in kept]},
        "D2": {"answer": answer},
        # Filled in the browser from the trace of an mpiexec run (mpi_run.py).
        "B3": {"needs_mpi": True},
        "C9": {"needs_mpi": True},
    }
    return {
        "question": question,
        "settings": {"shards": n_shards, "nprobe": nprobe, "nlist": nlist, "top_k": top_k,
                     "local_top_m": local_m, "dim": dim},
        "vocab": vocab,
        "parts": PARTS,
        "steps": [dict(step, data=data[step["code"]]) for step in STEPS],
    }
