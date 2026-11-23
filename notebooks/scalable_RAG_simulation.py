"""Narrated, step-by-step simulation of the project's sharded FAISS retrieval path.

Runs the same sequence of operations as the real system on a nine-document toy
corpus. For every step it prints who runs it (which MPI process, and which thread or
device in the real project), what it does in plain words, which project code does it,
and what it produced in this run:

  Part A  offline build      scripts/ingest_beir.py, scripts/build_index.py
  Part B  startup            scripts/run_bench_mpi.py, main()
  Part C  answering          Stages 1-4 of scripts/run_bench_mpi.py (--schedule sequential)
  Part D  generation         the RAG steps after retrieval, outside this project (simulated)

Run (P processes = 1 coordinator + P-1 shard workers):
    mpiexec -n 4 .venv/bin/python scalable_RAG_simulation.py
    mpiexec -n 4 .venv/bin/python scalable_RAG_simulation.py --step   # pause after each step
    mpiexec -n 4 .venv/bin/python scalable_RAG_simulation.py \\
        --query "distributed faiss search" --query "neural network models"
    # --trace-out run.json records every batch for notebooks/rag_simulation_visualized.ipynb

Stand-ins for the real components; everything else calls the project's own code in
src/sharded_faiss or mirrors it:
  * the encoder counts 12 vocabulary words instead of running all-MiniLM-L6-v2;
  * k=4, m=2, nlist=2, nprobe=1 replace k=10, m=50, nlist<=4096, nprobe=16, so the
    effect of each parameter is visible on nine documents;
  * Part A runs on rank 0 while the shard ranks wait, where the real build is a
    separate program run beforehand;
  * Part D calls no language model.

mpiexec -n 4 .venv/bin/python scalable_RAG_simulation.py --step    # pauses after each step
mpiexec -n 4 .venv/bin/python scalable_RAG_simulation.py --query "distributed faiss search"

"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
import threading
import traceback
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

import faiss
import numpy as np
from mpi4py import MPI

# Lets the script run from a checkout without `pip install -e .`.
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from sharded_faiss.config import IndexConfig  # noqa: E402
from sharded_faiss.index.faiss_factory import build_index, load_index, save_index  # noqa: E402
from sharded_faiss.index.search import batch_search_topk  # noqa: E402
from sharded_faiss.merge.topk import CandidateList, parallel_merge_topk  # noqa: E402
from sharded_faiss.rerank.bm25 import BM25Index  # noqa: E402
from sharded_faiss.shard.partition import hash_partition  # noqa: E402
from sharded_faiss.shard.storage import ShardStore  # noqa: E402

COORDINATOR = 0
TOP_K = 4          # project: --k 10, documents in the final answer
LOCAL_TOP_M = 2    # project: --m 50, candidates each shard returns per question
NLIST = 2          # project: --nlist 4096 requested, clamped to the shard size
NPROBE = 1         # project: --nprobe 16, cells opened per question
MERGE_THREADS = 4  # project: --merge-threads 4
WIDTH = 78

VOCAB = [
    "machine", "learning", "retrieval", "distributed",
    "faiss", "vector", "search", "parallel",
    "database", "neural", "network", "index",
]
DIM = len(VOCAB)

CORPUS = [
    (1, "Machine learning uses neural network models"),
    (2, "Distributed retrieval searches document collections"),
    (3, "FAISS provides efficient vector search"),
    (4, "Parallel computing distributes search workloads"),
    (5, "Vector databases store document embeddings"),
    (6, "Machine learning models generate embeddings"),
    (7, "Distributed FAISS performs parallel retrieval"),
    (8, "Neural networks learn vector representations"),
    (9, "Database indexing improves search efficiency"),
]
CORPUS_TEXT = dict(CORPUS)

PROMPT_TEMPLATE = (
    "Answer the question using only the context below. Cite sources as [D#].\n"
    "\n"
    "Context:\n"
    "{context}\n"
    "\n"
    "Question: {question}\n"
    "Answer:"
)

GLOSSARY = [
    ("Coordinator", "MPI rank 0, the front desk: takes the questions, turns them into "
                    "numbers, sends them out, then collects and ranks the answers."),
    ("Shard worker", "MPI ranks 1..S: each keeps one slice (shard) of the documents and "
                     "searches only that slice."),
    ("Process / PID", "a running program with its own memory; the operating system "
                      "gives each one a process id (PID). mpiexec starts one per rank."),
    ("MPI", "the messaging system the processes use to talk. SEND = a process hands "
            "bytes to MPI; RECV = a process gets them. Broadcast = one sender, every "
            "process receives the same message; gather = every process sends, one "
            "receives them all."),
    ("OpenMP thread", "a helper inside one process that shares its memory; FAISS splits "
                      "a batch of questions across a pool of them."),
    ("CPU core", "the hardware that runs a thread. The operating system decides which "
                 "core runs which thread, and takes turns when there are more threads "
                 "than cores."),
    ("Embedding", "a list of numbers describing what a text is about; similar texts get "
                  "similar numbers."),
    ("FAISS index", "a structure that finds the stored embeddings closest to a question's "
                    "embedding without comparing against every one."),
    ("RAG", "Retrieval-Augmented Generation: find relevant documents first, then let a "
            "language model answer using them. The [RAG box N] tags refer to RAG.png."),
]


# ---------------------------------------------------------------------------
# Toy encoder and formatting helpers
# ---------------------------------------------------------------------------

def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def encode(text: str) -> np.ndarray:
    """L2-normalised term-frequency vector over VOCAB (float32, shape (DIM,)).

    Unit length makes the inner product used by the indexes equal to cosine
    similarity, as normalize_embeddings=True does for the real encoder. Text with no
    VOCAB word maps to the zero vector.
    """
    tokens = tokenize(text)
    vector = np.array([tokens.count(word) for word in VOCAB], dtype=np.float32)
    norm = np.linalg.norm(vector)
    if norm > 0:
        vector /= norm
    return vector


def label(doc_id: int) -> str:
    return f"D{doc_id}"


def labels(doc_ids) -> str:
    return ", ".join(label(int(d)) for d in doc_ids) or "-"


def describe_vector(vector: np.ndarray) -> str:
    terms = [f"{VOCAB[i]}={vector[i]:.2f}" for i in np.flatnonzero(vector)]
    return " ".join(terms) if terms else "(all zeros)"


def describe_hits(ids: np.ndarray, scores: np.ndarray) -> str:
    hits = [f"{label(int(d))} ({s:.3f})" for d, s in zip(ids, scores, strict=True) if d >= 0]
    padding = int(np.sum(np.asarray(ids) < 0))
    if padding:
        hits.append(f"{padding} empty slot{'s' if padding > 1 else ''}")
    return ", ".join(hits) if hits else "(nothing)"


def cell_members(index) -> list[list[int]]:
    """Global doc ids stored in each cell of an IndexIDMap2-wrapped IVF index."""
    ivf = faiss.extract_index_ivf(index)
    id_map = faiss.vector_to_array(index.id_map)
    members = []
    for cell in range(ivf.nlist):
        size = ivf.invlists.list_size(cell)
        rows = faiss.rev_swig_ptr(ivf.invlists.get_ids(cell), size) if size else []
        members.append([int(id_map[r]) for r in rows])
    return members


def describe_cells(members: list[list[int]]) -> str:
    return " | ".join(f"cell {c}: {labels(m)}" for c, m in enumerate(members))


def wrap(text: str, indent: str) -> str:
    return textwrap.fill(text, WIDTH, initial_indent=indent, subsequent_indent=indent)


def os_thread_count() -> int | None:
    """Threads the operating system reports for this process; None where unreadable."""
    task_dir = Path("/proc/self/task")
    if task_dir.is_dir():  # Linux
        return len(list(task_dir.iterdir()))
    if sys.platform == "darwin":
        out = subprocess.run(["ps", "-M", "-p", str(os.getpid())],
                             capture_output=True, text=True, check=False).stdout
        return max(0, len(out.splitlines()) - 1)  # one line per thread after the header
    return None


def cpu_layout() -> str:
    """Logical CPU count, with the performance/efficiency split on Apple silicon."""
    total = os.cpu_count() or 0
    if sys.platform == "darwin":
        try:
            perf, eff = (
                int(subprocess.run(["sysctl", "-n", key], capture_output=True, text=True,
                                   check=True).stdout)
                for key in ("hw.perflevel0.logicalcpu", "hw.perflevel1.logicalcpu"))
            return f"{total} CPU cores ({perf} performance + {eff} efficiency)"
        except (subprocess.CalledProcessError, ValueError, OSError):
            pass
    return f"{total} CPU cores"


def openmp_slices(nq: int, threads: int) -> list[list[int]]:
    """Question indices each OpenMP thread gets; threads beyond the list get none.

    Mirrors IndexIVF::search in FAISS (default parallel_mode 0): the batch is cut into
    min(nq, threads) slices of consecutive questions, one slice per thread.
    """
    n_slices = min(nq, threads)
    return [list(range(nq * i // n_slices, nq * (i + 1) // n_slices)) for i in range(n_slices)]


def openmp_split(nq: int, threads: int) -> str:
    slices = openmp_slices(nq, threads)
    n_slices = len(slices)
    parts = [f"thread {i} <- {', '.join(f'q{q + 1}' for q in qs)}"
             for i, qs in enumerate(slices)]
    if threads > n_slices:
        idle = (f"thread {n_slices}" if threads - n_slices == 1
                else f"threads {n_slices}-{threads - 1}")
        parts.append(f"{idle}: no work")
    return " | ".join(parts)


@dataclass
class Narrator:
    """Prints the walkthrough on rank 0; other ranks only contribute result lines."""

    comm: MPI.Comm
    pause_enabled: bool = False
    _printed_any: bool = False

    @property
    def on_coordinator(self) -> bool:
        return self.comm.rank == COORDINATOR

    def pause(self) -> None:
        if self.pause_enabled and self._printed_any:
            try:
                input("\n  [step mode] press Enter to continue to the next step ")
            except EOFError:
                self.pause_enabled = False
        self._printed_any = True

    def part(self, letter: str, title: str, intro: str) -> None:
        if not self.on_coordinator:
            return
        self.pause()
        heading = f"PART {letter}  {title}" if letter else title
        print(f"\n{'#' * WIDTH}\n#  {heading}\n{'#' * WIDTH}")
        print(wrap(intro, "   "))

    def step(self, code: str, title: str, who: str, what: str, real: str,
             rag_box: int | None = None) -> None:
        if not self.on_coordinator:
            return
        self.pause()
        tag = f"  [RAG box {rag_box}]" if rag_box else ""
        print(f"\n{'=' * WIDTH}\n STEP {code}  {title}{tag}\n{'=' * WIDTH}")
        for heading, text in (("WHO / WHERE", who), ("WHAT HAPPENS", what), ("REAL PROJECT", real)):
            print(textwrap.fill(text, WIDTH, initial_indent=f" {heading:<14}",
                                subsequent_indent=" " * 15))
        print(f"{'-' * WIDTH}\n RESULT IN THIS RUN")

    def say(self, text: str, rank: int = COORDINATOR) -> None:
        if self.on_coordinator:
            print(f"   [rank {rank}] {text}")

    def note(self, text: str) -> None:
        if self.on_coordinator:
            print(wrap(text, "   "))

    def block(self, lines: list[str]) -> None:
        if self.on_coordinator:
            for line in lines:
                print(f"   {line}")


# ---------------------------------------------------------------------------
# Part A: offline build (rank 0 plays scripts/build_index.py)
# ---------------------------------------------------------------------------

def build_shard_index(vectors: np.ndarray, ids: np.ndarray):
    """IVF-Flat shard index built as faiss_factory.build_index builds kind="ivf_flat".

    Differs only in nlist: the project's clamp (_effective_nlist) gives a shard of a few
    documents a single cell, which would hide the cell probing this simulation shows.
    """
    nlist = max(1, min(NLIST, len(ids)))
    quantizer = faiss.IndexFlat(DIM, faiss.METRIC_INNER_PRODUCT)
    ivf = faiss.IndexIVFFlat(quantizer, DIM, nlist, faiss.METRIC_INNER_PRODUCT)
    ivf.cp.min_points_per_centroid = 1  # FAISS warns below 39 training points per cell
    ivf.train(vectors)
    ivf.nprobe = min(NPROBE, nlist)
    index = faiss.IndexIDMap2(ivf)
    index.add_with_ids(vectors, ids)
    return index


def build_one_shard(shard: int, mask: np.ndarray, ids: np.ndarray, vectors: np.ndarray,
                    root: Path) -> list[str]:
    """Write one shard's files and index; mirrors build_index.py's _build_one_shard."""
    shard_dir = root / f"shard_{shard:04d}"
    rows = [{"id": int(i), "text": CORPUS_TEXT[int(i)]} for i in ids[mask]]
    ShardStore(shard_dir=shard_dir).write(ids=ids[mask], vectors=vectors[mask], meta_rows=rows)
    who = f"shard {shard} on thread {threading.current_thread().name}"
    lines = [f"{who}: wrote ids.npy, vectors.npy, meta.jsonl ({len(rows)} documents)"]
    if not rows:
        lines.append(f"{who}: no documents, so no index file; its worker will return empty slots")
        return lines
    index = build_shard_index(vectors[mask], ids[mask])
    ivf = faiss.extract_index_ivf(index)
    save_index(index, shard_dir / "faiss.index",
               IndexConfig(kind="ivf_flat", dim=DIM, nlist=ivf.nlist, nprobe=ivf.nprobe))
    lines.append(f"{who}: trained {ivf.nlist} cell centre(s), placed the documents -> "
                 f"{describe_cells(cell_members(index))}")
    lines.append(f"{who}: saved faiss.index "
                 f"({(shard_dir / 'faiss.index').stat().st_size} bytes)")
    return lines


def offline_build(nar: Narrator, n_shards: int) -> Path:
    """Run Part A on rank 0 and return the index folder on every rank.

    The shard ranks wait in the final broadcast, as they would wait for build_index.py
    to finish before mpirun starts them.
    """
    root = None
    if nar.on_coordinator:
        root = Path(tempfile.mkdtemp(prefix="rag_sim_index_"))
        nar.part("A", "OFFLINE BUILD - prepare the library once, before any question",
                 "Before anyone can ask a question, the documents are turned into numbers "
                 "and organised into searchable shards. In the real project this is a "
                 "separate program, run once, whose output is a folder of files on disk. "
                 "Here rank 0 plays that program while the shard workers wait.")

        nar.step("A1", "Load the documents",
                 who="Offline builder (here: rank 0). Shard workers are idle.",
                 what="Read every document together with its unique id number. This "
                      "collection is the library the system will search.",
                 real="scripts/ingest_beir.py downloads a public BEIR benchmark (scifact: "
                      "5,183 documents; trec-covid: 171,332) and writes data/<name>.jsonl "
                      "with one {\"id\", \"text\"} line per document.",
                 rag_box=1)
        for doc_id, text in CORPUS:
            nar.say(f"{label(doc_id)}  \"{text}\"")

        nar.step("A2", "Turn every document into numbers (embedding)",
                 who="Offline builder, one process. Real project: the Apple GPU (MPS) "
                     "when available.",
                 what="An encoder reads each document and outputs a fixed-length list of "
                      "numbers, its embedding. Documents about similar things get similar "
                      "numbers, so finding relevant documents becomes finding nearby lists "
                      "of numbers. Each list is scaled to length 1, so multiplying two "
                      "lists element by element and adding up (the inner product) gives "
                      "their similarity: 1 = same direction, 0 = nothing in common.",
                 real="scripts/build_index.py calls Encoder.encode_texts() "
                      "(src/sharded_faiss/embed/encoder.py): the sentence-transformer "
                      "all-MiniLM-L6-v2, 384 numbers per document, batches of 64. This "
                      "simulation counts 12 vocabulary words instead, so its lists have 12 "
                      "numbers.",
                 rag_box=2)
        ids = np.array([doc_id for doc_id, _ in CORPUS], dtype=np.int64)
        t0 = MPI.Wtime()
        vectors = np.stack([encode(text) for _, text in CORPUS]).astype(np.float32)
        t_encode = MPI.Wtime() - t0
        nar.note(f"Vocabulary ({DIM} words): {', '.join(VOCAB)}")
        for doc_id, vector in zip(ids, vectors, strict=True):
            nar.say(f"{label(int(doc_id))} -> {describe_vector(vector)}")
        nar.say(f"{vectors.shape[0]} documents x {DIM} numbers = {vectors.nbytes} bytes, "
                f"{t_encode * 1e3:.3f} ms")

        nar.step("A3", "Split the library into shards",
                 who="Offline builder.",
                 what=f"Each document goes to shard (id mod {n_shards}): the remainder when "
                      f"its id is divided by the number of shards. The rule needs no lookup "
                      f"table, gives the same answer on every run, and makes shard sizes "
                      f"differ by at most one document.",
                 real="hash_partition() in src/sharded_faiss/shard/partition.py, called by "
                      "build_index.py after encoding.")
        shard_of = hash_partition(ids, n_shards)
        for doc_id, s in zip(ids, shard_of, strict=True):
            nar.say(f"{label(int(doc_id))}: {doc_id} mod {n_shards} = {s} -> shard {s} "
                    f"(searched later by rank {s + 1})")

        nar.step("A4", "Build one search index per shard, all shards at once",
                 who="Offline builder: one thread per shard, working in parallel (data "
                     "parallelism). FAISS adds its own OpenMP threads inside each build.",
                 what="For each shard: save its ids, numbers and texts to disk; group its "
                      "documents into cells around a few centre points (k-means), so a "
                      "later search can open only the cells near the question instead of "
                      "reading every document (this index type is called IVF, inverted "
                      "file); store each document in its cell; save the index file.",
                 real="_build_one_shard() in a ThreadPoolExecutor: ShardStore.write() saves "
                      "ids.npy, vectors.npy, meta.jsonl; faiss_factory.build_index("
                      "kind='ivf_flat') trains nlist cells (4096 requested, reduced for "
                      "small shards), adds the vectors with their ids (IndexIDMap2) and "
                      "sets nprobe=16; save_index() writes faiss.index. Here nlist=2, "
                      "nprobe=1.")
        with ThreadPoolExecutor(max_workers=n_shards, thread_name_prefix="build") as pool:
            reports = list(pool.map(
                lambda s: build_one_shard(s, shard_of == s, ids, vectors, root),
                range(n_shards)))
        for report in reports:
            for line in report:
                nar.say(line)
        nar.note(f"Index folder: {root}  (deleted when the simulation ends)")
    return nar.comm.bcast(root, root=COORDINATOR)


# ---------------------------------------------------------------------------
# Part B: startup (scripts/run_bench_mpi.py main())
# ---------------------------------------------------------------------------

@dataclass
class RankState:
    """What one rank holds in memory once startup is complete."""

    index: faiss.Index | None = None  # shard workers: their IVF index
    members: list[list[int]] = field(default_factory=list)
    bm25: BM25Index | None = None     # coordinator: lexical index over every text
    exact: faiss.Index | None = None  # coordinator: brute-force index, for recall only
    doc_text: dict[int, str] = field(default_factory=dict)
    os_threads: int | None = None     # last measured OS thread count of this process
    placement: list[dict] = field(default_factory=list)  # coordinator: step B3 reports


def startup(nar: Narrator, root: Path, threads: int) -> RankState:
    comm, rank, n_shards = nar.comm, nar.comm.rank, nar.comm.size - 1
    state = RankState()
    nar.part("B", "STARTUP - launch the processes and load the library into memory",
             f"The serving program starts as {n_shards + 1} cooperating processes under "
             f"MPI: one coordinator and one worker per shard. Each loads what it needs "
             f"into memory before the first question arrives.")

    nar.step("B1", "Each shard worker loads its own index",
             who=f"Shard workers (ranks 1-{n_shards}), at the same time. Files are read "
                 f"from disk; nothing travels over MPI.",
             what="Each worker opens only its own shard's index file. From now on that "
                  "worker is the only process that can search that shard.",
             real="mpirun -np S+1 python scripts/run_bench_mpi.py --index-root "
                  "indexes/<corpus>/s<S> --shards S. In main() each shard rank calls "
                  "load_index(shard_XXXX/faiss.index); set_faiss_threads(--omp-threads) "
                  "fixes how many OpenMP threads its searches may use.")
    lines: list[str] = []
    if rank != COORDINATOR:
        faiss.omp_set_num_threads(threads)
        path = root / f"shard_{rank - 1:04d}" / "faiss.index"
        if path.exists():
            state.index = load_index(path)
            state.members = cell_members(state.index)
            ivf = faiss.extract_index_ivf(state.index)
            lines.append(f"loaded {path.parent.name}/{path.name} ({path.stat().st_size} bytes): "
                         f"{state.index.ntotal} documents in {ivf.nlist} cell(s), opens "
                         f"{ivf.nprobe} per question")
            lines.append(f"  {describe_cells(state.members)}")
        else:
            lines.append(f"shard {rank - 1} has no documents; this worker will return empty slots")
        lines.append(f"  FAISS may use up to {faiss.omp_get_max_threads()} OpenMP threads here")
    for r, rank_lines in enumerate(comm.gather(lines, root=COORDINATOR) or []):
        for line in rank_lines:
            nar.say(line, rank=r)

    if nar.on_coordinator:
        nar.step("B2", "The coordinator loads the texts, the word index and the encoder",
                 who="Coordinator (rank 0). The shard workers are already waiting for the "
                     "first question.",
                 what="The coordinator keeps every document's text, for the word-based "
                      "re-ranking at the end (BM25) and to show the answers. It also "
                      "builds an exact, brute-force index over all documents: it never "
                      "answers questions, it only checks afterwards how many of the true "
                      "best matches the fast search found (recall). Finally it runs the "
                      "encoder once, so that loading the model is not counted as query "
                      "time.",
                 real="main() reads every shard's ids.npy, vectors.npy and meta.jsonl; "
                      "BM25Index.build(all_texts, ids); build_index(kind='flat') as the "
                      "exact 'gold' index; _run_mpi_coordinator() encodes the first batch "
                      "once as a warm-up. The toy encoder has nothing to load.")
        t0 = MPI.Wtime()
        all_ids, all_vecs, all_texts = [], [], []
        for sid in range(n_shards):
            store = ShardStore(shard_dir=root / f"shard_{sid:04d}")
            ids, vecs = store.load_ids_vectors()
            lines_meta = store.meta_path.read_text(encoding="utf-8").splitlines()
            all_ids.append(ids)
            all_vecs.append(vecs)
            all_texts.extend(json.loads(line)["text"] for line in lines_meta)
        ids = np.concatenate(all_ids).astype(np.int64)
        vecs = np.concatenate(all_vecs).astype(np.float32).reshape(-1, DIM)
        state.doc_text = dict(zip(ids.tolist(), all_texts, strict=True))
        state.bm25 = BM25Index.build(all_texts, ids.tolist())
        state.exact = build_index(IndexConfig(kind="flat", dim=DIM, metric="ip"), vecs, ids=ids)
        t_load = MPI.Wtime() - t0
        n_terms = len({tok for text in all_texts for tok in tokenize(text)})
        nar.say(f"read {len(all_texts)} texts and a {vecs.shape[0]}x{DIM} vector table "
                f"from {n_shards} shard folders")
        nar.say(f"BM25 word index: {n_terms} distinct words, k1={state.bm25.k1}, b={state.bm25.b}")
        nar.say(f"exact index: {state.exact.ntotal} documents, compares against all of them")
        nar.say(f"startup on the coordinator took {t_load * 1e3:.3f} ms")

    describe_placement(nar, state, threads)
    return state


def describe_placement(nar: Narrator, state: RankState, threads: int) -> None:
    """Step B3: every rank reports its process and threads; rank 0 prints the picture."""
    comm = nar.comm
    nar.step("B3","Where the processes and threads run on this machine",
             who="Every process reports itself; the operating system decides the cores.",
             what=f"mpiexec started {comm.size} separate processes, each with its own "
                  f"memory and process id (PID). Inside each shard worker, FAISS keeps a "
                  f"pool of up to {threads} OpenMP threads that share that worker's memory "
                  f"and split its searches; OpenMP creates the pool at the worker's first "
                  f"search and reuses it afterwards. The operating system places every "
                  f"thread on a free CPU core and may move it at any time.",
             real="--omp-threads sets the pool size per shard rank (set_faiss_threads). On "
                  "the measured Apple M4 (4 performance + 6 efficiency cores) macOS cannot "
                  "bind threads to cores, so runs use mpirun --bind-to none and the "
                  "scheduler decides (docs/single_machine_limits.md, L2). On a Linux "
                  "cluster, mpirun --bind-to core and OMP_PLACES / OMP_PROC_BIND can pin "
                  "ranks and threads.")
    state.os_threads = os_thread_count()
    report = {"pid": os.getpid(), "host": MPI.Get_processor_name(),
              "os_threads": state.os_threads, "omp": faiss.omp_get_max_threads(),
              "has_index": state.index is not None}
    reports = comm.gather(report, root=COORDINATOR)
    if not nar.on_coordinator:
        return
    state.placement = reports
    hosts = sorted({r["host"] for r in reports})
    if len(hosts) == 1:
        nar.say(f"all {comm.size} processes run on machine '{hosts[0]}': {cpu_layout()}")
    for rank, r in enumerate(reports):
        where = f" on '{r['host']}'" if len(hosts) > 1 else ""
        os_thr = r["os_threads"] if r["os_threads"] is not None else "n/a"
        if rank == COORDINATOR:
            nar.say(f"PID {r['pid']}{where}  coordinator: encode, MPI calls, merge, rerank; "
                    f"OS threads now: {os_thr}", rank=rank)
        elif r["has_index"]:
            nar.say(f"PID {r['pid']}{where}  shard {rank - 1} worker: OpenMP pool of up to "
                    f"{r['omp']} threads; OS threads now: {os_thr}", rank=rank)
        else:
            nar.say(f"PID {r['pid']}{where}  shard {rank - 1} worker: empty shard, never "
                    f"searches; OS threads now: {os_thr}", rank=rank)
    busy = sum(r["omp"] for r in reports[1:] if r["has_index"])
    cores = os.cpu_count() or 0
    verdict = ("more threads than cores, so the operating system takes turns between them"
               if busy > cores else "enough cores for every search thread")
    nar.say(f"when every shard searches at once: up to {busy} search threads for {cores} "
            f"cores: {verdict}")


# ---------------------------------------------------------------------------
# Part C: answering one micro-batch (scripts/run_bench_mpi.py, Stages 1-4)
# ---------------------------------------------------------------------------

def serve_batch(comm: MPI.Comm, state: RankState) -> bool:
    """Shard worker side of one micro-batch, as _run_mpi_shard(); False on stop."""
    t0 = MPI.Wtime()
    nq = comm.bcast(None, root=COORDINATOR)
    wait_nq = MPI.Wtime() - t0
    if nq == 0:
        comm.gather(None, root=COORDINATOR)
        return False
    t0 = MPI.Wtime()
    q_vecs = np.asarray(comm.bcast(None, root=COORDINATOR), dtype=np.float32)
    wait_vecs = MPI.Wtime() - t0

    t0 = MPI.Wtime()
    if state.index is not None:
        found = batch_search_topk(state.index, q_vecs, LOCAL_TOP_M)
        ids, scores = found.ids, found.scores
    else:
        ids = np.full((nq, LOCAL_TOP_M), -1, dtype=np.int64)
        scores = np.full((nq, LOCAL_TOP_M), -np.inf, dtype=np.float32)
    t_search = MPI.Wtime() - t0
    results = [CandidateList(ids=ids[qi], scores=scores[qi]) for qi in range(nq)]
    t0 = MPI.Wtime()
    comm.gather(results, root=COORDINATOR)
    t_send = MPI.Wtime() - t0

    # Narration only from here on: measuring threads (a `ps` call on macOS) after the
    # reply keeps it out of the coordinator's measured gather wait.
    threads_before, state.os_threads = state.os_threads, os_thread_count()
    pool = faiss.omp_get_max_threads()
    opened_cells: list[list[int]] = []
    if state.index is None:
        lines = [f"PID {os.getpid()}: empty shard, so no FAISS call and no OpenMP threads"]
        lines += [f"  q{qi + 1}: no documents -> {describe_hits(ids[qi], scores[qi])}"
                  for qi in range(nq)]
    else:
        lines = [f"PID {os.getpid()}: one FAISS call for all {nq} question(s), "
                 f"{t_search * 1e3:.3f} ms"]
        if threads_before is not None and state.os_threads is not None:
            change = state.os_threads - threads_before
            how = (f"+{change}: OpenMP created its pool at this first search"
                   if change > 0 else "pool already there and reused")
            lines.append(f"  OS threads in this process: {threads_before} before the search, "
                         f"{state.os_threads} after ({how})")
        lines.append(f"  OpenMP pool of {pool} thread(s) splits the batch: "
                     f"{openmp_split(nq, pool)}")
        ivf = faiss.extract_index_ivf(state.index)
        opened = ivf.quantizer.search(q_vecs, ivf.nprobe)[1]
        for qi in range(nq):
            open_cells = [int(c) for c in opened[qi] if c >= 0]
            opened_cells.append(open_cells)
            skipped = [c for c in range(len(state.members)) if c not in open_cells]
            opened_txt = ", ".join(f"cell {c} ({labels(state.members[c])})" for c in open_cells)
            skipped_txt = ", ".join(f"cell {c} ({labels(state.members[c])})" for c in skipped)
            lines.append(f"  q{qi + 1}: opened {opened_txt}"
                         + (f"; skipped {skipped_txt}" if skipped else ""))
            lines.append(f"       best {LOCAL_TOP_M}: {describe_hits(ids[qi], scores[qi])}")
    received = [
        (f"bcast #1: nq = {nq}", len(pickle.dumps(nq)), wait_nq),
        (f"bcast #2: {nq}x{DIM} question table", len(pickle.dumps(q_vecs)), wait_vecs),
    ]
    comm.gather({"lines": lines, "search_s": t_search, "received": received,
                 "reply_bytes": len(pickle.dumps(results)), "send_s": t_send,
                 "pid": os.getpid(), "pool": pool, "threads_before": threads_before,
                 "threads_after": state.os_threads, "cells": state.members,
                 "opened": opened_cells, "ids": ids.tolist(),
                 "scores": np.where(ids >= 0, scores, np.nan).tolist()},
                root=COORDINATOR)
    return True


@dataclass
class Timings:
    encode: float = 0.0
    fanout: float = 0.0
    search_max: float = 0.0
    gather_wait: float = 0.0
    merge: float = 0.0
    rerank: float = 0.0
    fanout_bytes: int = 0
    gather_bytes: int = 0


def answer_batch(nar: Narrator, state: RankState, queries: list[str], batch_no: int) -> dict:
    """Coordinator side of one micro-batch, as _run_mpi_coordinator() --schedule sequential.

    Returns the batch's trace record (what --trace-out writes).
    """
    comm, n_shards, nq = nar.comm, nar.comm.size - 1, len(queries)
    t = Timings()

    nar.step(f"C1 (batch {batch_no})", "Collect the questions into a micro-batch",
             who="Coordinator. The shard workers are waiting for the next MPI message.",
             what="Questions are handled in small groups (micro-batches), so that one MPI "
                  "message and one FAISS call serve several questions at once.",
             real="_run_mpi_coordinator() cuts the --queries (200) test questions into "
                  "batches of --mpi-batch (16). The project samples its questions from the "
                  "corpus (_load_query_texts); here you type them.",
             rag_box=4)
    for qi, q in enumerate(queries):
        nar.say(f"q{qi + 1}: \"{q}\"")

    nar.step("C2  STAGE 1", "Encode the questions",
             who="Coordinator only. Real project: thread 'Enc' (Thread-1), running the "
                 "model on the Apple GPU.",
             what="Each question is turned into numbers with the same encoder used for "
                  "the documents in step A2; otherwise question and document numbers could "
                  "not be compared. Words the encoder does not know are ignored.",
             real="Encoder.encode_texts(batch) in _run_mpi_coordinator(). On the measured "
                  "machine this stage is about 89% of the time per question.",
             rag_box=5)
    t0 = MPI.Wtime()
    q_vecs = np.stack([encode(q) for q in queries]).astype(np.float32)
    t.encode = MPI.Wtime() - t0
    for qi, (q, vector) in enumerate(zip(queries, q_vecs, strict=True)):
        nar.say(f"q{qi + 1} -> {describe_vector(vector)}")
        unknown = sorted({w for w in tokenize(q) if w not in VOCAB})
        if unknown:
            nar.say(f"     unknown words, ignored: {', '.join(unknown)}")
        if not vector.any():
            nar.say("     WARNING: no known word, so every similarity is 0 and the search "
                    "order is arbitrary; only BM25 (Stage 4) can still rank")
    nar.say(f"{nq} x {DIM} numbers = {q_vecs.nbytes} bytes, {t.encode * 1e3:.3f} ms")

    nar.step("C3  STAGE 2a", "Send the questions to every shard (MPI broadcast)",
             who="Coordinator sends, every shard worker receives. Real project: the "
                 "coordinator's main thread (Thread-2).",
             what="The coordinator first broadcasts how many questions are coming (0 would "
                  "mean 'stop'), then the questions' numbers. Broadcast = the same message "
                  "delivered to every worker. Only numbers travel: the workers never see "
                  "the question text. Each worker has been sitting in a RECV since its "
                  "previous message; it wakes up when the bytes arrive. Open MPI chooses "
                  "the route (directly, or relayed through other ranks in a tree); on one "
                  "machine the bytes move through shared memory, between machines over the "
                  "network.",
             real="round_trip(): comm.bcast(nq), then comm.bcast(q_vecs); mpi4py packs "
                  "each Python object into bytes (pickle). The shard ranks receive them in "
                  "_run_mpi_shard().",
             rag_box=6)
    t0 = MPI.Wtime()
    comm.bcast(nq, root=COORDINATOR)
    comm.bcast(q_vecs, root=COORDINATOR)
    t.fanout = MPI.Wtime() - t0
    # Gathering right away keeps step pauses and printing out of the measured wait.
    t0 = MPI.Wtime()
    gathered = comm.gather(None, root=COORDINATOR)[1:]
    t.gather_wait = MPI.Wtime() - t0
    narration = comm.gather(None, root=COORDINATOR)[1:]
    t.search_max = max(n["search_s"] for n in narration)
    t.gather_bytes = sum(n["reply_bytes"] for n in narration)
    count_bytes, vec_bytes = len(pickle.dumps(nq)), len(pickle.dumps(q_vecs))
    t.fanout_bytes = (count_bytes + vec_bytes) * n_shards
    workers = f"ranks 1-{n_shards}" if n_shards > 1 else "rank 1"
    nar.say(f"SEND  bcast #1 -> {workers}: nq = {nq} (a Python int, {count_bytes} bytes "
            f"once pickled)")
    nar.say(f"SEND  bcast #2 -> {workers}: {nq}x{DIM} float32 question table "
            f"({vec_bytes} bytes once pickled)")
    nar.say(f"      both SENDs returned after {t.fanout * 1e3:.3f} ms; a sender may finish "
            f"before every worker has the data")
    for r, payload in enumerate(narration, start=1):
        for what, nbytes, waited in payload["received"]:
            nar.say(f"RECV  {what} from rank 0, {nbytes} bytes, after waiting "
                    f"{waited * 1e3:.3f} ms", rank=r)
    nar.note("A worker's wait for bcast #1 is all the time it sat idle since its previous "
             "message: the coordinator's encoding, the printing, and your typing or "
             "pauses. bcast #2 follows right behind it.")

    nar.step("C4  STAGE 2b", "Every shard searches its own slice, all at the same time",
             who=f"Shard workers (ranks 1-{n_shards}) in parallel = MPI data parallelism. "
                 f"Inside each worker, OpenMP threads split the batch's questions = thread "
                 f"data parallelism. The coordinator waits.",
             what=f"Each worker compares every question with its cell centres, opens the "
                  f"{NPROBE} closest cell(s), scores each document inside, and keeps its "
                  f"best {LOCAL_TOP_M}. Documents in unopened cells are skipped: that is "
                  f"what makes the search fast, and why it can miss a good match (the "
                  f"search is approximate). The number after each document is its "
                  f"similarity, 0 to 1. Each worker also shows its OpenMP threads: how "
                  f"many threads its process has, and which questions each thread got.",
             real="_run_mpi_shard(): batch_search_topk(index, q_vecs, m=50), one FAISS call "
                  "for the whole batch so its OpenMP threads can share the questions; "
                  "nprobe=16 cells; one CandidateList per question.")
    for r, payload in enumerate(narration, start=1):
        for line in payload["lines"]:
            nar.say(line, rank=r)

    nar.step("C5  STAGE 2c", "Collect every shard's candidates (MPI gather)",
             who="Every shard worker sends, the coordinator receives. Real project: the "
                 "coordinator's main thread.",
             what="Gather is the reverse of broadcast: each worker sends its own list and "
                  "the coordinator receives them all. The coordinator cannot go on until "
                  "the slowest shard has answered, so the slowest shard sets the pace.",
             real="comm.gather(batch_results) on the shards, comm.gather(None) on rank 0. "
                  "With --timeout-s > 0 each shard sends its lists point-to-point, tagged "
                  "with the batch number, and the coordinator stops waiting at a deadline, "
                  "dropping late shards: fewer good matches, but no long waits. A late "
                  "reply is received and discarded in a later batch.")
    for r, payload in enumerate(narration, start=1):
        nar.say(f"SEND  gather -> rank 0: {nq} candidate list(s) of {LOCAL_TOP_M} ids + "
                f"{LOCAL_TOP_M} scores, {payload['reply_bytes']} bytes once pickled; the "
                f"call returned after {payload['send_s'] * 1e3:.3f} ms", rank=r)
    nar.say(f"RECV  gather from {workers}: one call returns all {n_shards} replies "
            f"together, {t.gather_bytes} bytes; waited {t.gather_wait * 1e3:.3f} ms, which "
            f"includes the slowest shard's search ({t.search_max * 1e3:.3f} ms)")

    nar.step("C6  STAGE 3", "Merge the shard lists into one ranking",
             who="Coordinator. Real project: thread 'Merg' (Thread-3).",
             what=f"{n_shards} lists of {LOCAL_TOP_M} candidates become one list of the "
                  f"{TOP_K} highest similarities overall. Every document lives in exactly "
                  f"one shard, so no document can appear twice.",
             real="merge_rerank() -> parallel_merge_topk(lists, k=10, merge_threads=4) in "
                  "src/sharded_faiss/merge/topk.py: threads each merge a share of the "
                  "lists, then one final merge combines their results.")
    per_query = [[shard_lists[qi] for shard_lists in gathered] for qi in range(nq)]
    t0 = MPI.Wtime()
    merged = [parallel_merge_topk(lists, TOP_K, MERGE_THREADS) for lists in per_query]
    t.merge = MPI.Wtime() - t0
    if n_shards <= MERGE_THREADS:
        nar.say(f"{n_shards} lists, {MERGE_THREADS} threads: too few lists to split, so "
                f"parallel_merge_topk merges them in one pass")
    for qi, m in enumerate(merged):
        n_cands = sum(int(np.sum(cl.ids >= 0)) for cl in per_query[qi])
        nar.say(f"q{qi + 1}: {n_cands} candidates -> top {TOP_K}: {describe_hits(m.ids, m.scores)}")

    nar.step("C7  STAGE 4", "Re-rank by shared words (BM25)",
             who="Coordinator, same thread as the merge.",
             what="The similarity numbers capture overall meaning; BM25 checks exact word "
                  "overlap, giving more weight to rare words and less to long documents. "
                  f"The {TOP_K} merged documents are re-ordered by BM25 score; no new "
                  "document is added.",
             real="BM25Index.rerank(question, merged ids, k) in "
                  "src/sharded_faiss/rerank/bm25.py (k1=1.5, b=0.75), built in step B2.")
    t0 = MPI.Wtime()
    final = [state.bm25.rerank(q, m.ids.tolist(), TOP_K)
             for q, m in zip(queries, merged, strict=True)]
    t.rerank = MPI.Wtime() - t0
    rows_per_query = []
    for qi, (q, m, order) in enumerate(zip(queries, merged, final, strict=True)):
        dense = {int(d): float(s) for d, s in zip(m.ids, m.scores, strict=True)}
        dense_pos = {int(d): p for p, d in enumerate(m.ids, 1)}
        bm25 = {d: s for s, d in state.bm25.score_batch(q, order)}
        rows = [(d, dense[d], bm25[d]) for d in order]
        rows_per_query.append(rows)
        nar.say(f"q{qi + 1}:  new place | place after merge | doc | similarity | BM25")
        for pos, (d, dense_s, bm25_s) in enumerate(rows, 1):
            nar.say(f"     {pos:>9} | {dense_pos[d]:>17} | {label(d):<3} | "
                    f"{dense_s:>10.3f} | {bm25_s:.3f}")

    nar.step("C8  CHECK", "How many of the true best matches were found? (recall)",
             who="Coordinator, after the clock has stopped (not part of answering).",
             what=f"The exact index from step B2 compares each question with every "
                  f"document. Recall = the share of its top {TOP_K} that the fast, sharded "
                  f"search also returned. 1.00 means nothing was missed.",
             real="_recalls_in_order() in run_bench_mpi.py, reported as mean_recall@10.")
    exact_scores, exact_ids = state.exact.search(q_vecs, TOP_K)
    recalls = []
    for qi in range(nq):
        found = set(final[qi])
        truth = [int(d) for d in exact_ids[qi] if d >= 0]
        recall = len(found.intersection(truth)) / TOP_K
        recalls.append(recall)
        nar.say(f"q{qi + 1}: exact top {TOP_K} = {labels(truth)}; recall = {recall:.2f}")
        kth = float(min(merged[qi].scores)) if len(merged[qi].scores) else -np.inf
        shard_ids = {int(d) for cl in per_query[qi] for d in cl.ids}
        for d, s in zip(exact_ids[qi], exact_scores[qi], strict=True):
            d = int(d)
            if d < 0 or d in found:
                continue
            if np.isclose(s, kth):
                why = "tied with a document that was kept; either is correct"
            elif d not in shard_ids:
                why = (f"its shard did not return it (its cell was not opened, or it was "
                       f"below that shard's best {LOCAL_TOP_M})")
            else:
                why = f"cut at the merge (only the best {TOP_K} are kept)"
            nar.say(f"     missed {label(d)} (similarity {s:.3f}): {why}")

    prompts, answers = answer_beyond_project(nar, state, queries, rows_per_query)
    print_summary(nar, t, nq)
    print_message_log(nar, nq, narration)
    return {
        "batch": batch_no, "queries": queries, "query_vectors": q_vecs.tolist(),
        "timings": asdict(t), "messages": message_rows(nq, narration),
        "shards": [{k: v for k, v in payload.items() if k != "lines"}
                   for payload in narration],
        "merged": [{"ids": m.ids.tolist(), "scores": m.scores.tolist()} for m in merged],
        "final": [[{"id": d, "dense": dn, "bm25": bm} for d, dn, bm in rows]
                  for rows in rows_per_query],
        "exact_ids": exact_ids.tolist(), "recall": recalls,
        "prompts": prompts, "answers": answers,
    }


# ---------------------------------------------------------------------------
# Part D: generation, outside the project
# ---------------------------------------------------------------------------

def answer_beyond_project(nar: Narrator, state: RankState, queries: list[str],
                          rows_per_query: list[list[tuple[int, float, float]]],
                          ) -> tuple[list[str], list[str]]:
    """Steps D1-D2; returns the prompts and the simulated answers."""
    nar.step("D1", "Build the prompt: question + retrieved text",
             who="Coordinator here; in a full RAG system, the application server.",
             what="The retrieved documents are pasted into an instruction for the language "
                  "model, each tagged with its id so the answer can cite it. Documents that "
                  "share nothing with the question (similarity 0 and BM25 0) are left out.",
             real="Not part of this repository: the project stops at the ranked list of "
                  "step C7.",
             rag_box=7)
    contexts, prompts, answers = [], [], []
    for qi, (q, rows) in enumerate(zip(queries, rows_per_query, strict=True)):
        kept = [d for d, dense_s, bm25_s in rows if dense_s > 0 or bm25_s > 0]
        dropped = [d for d, _, _ in rows if d not in kept]
        contexts.append(kept)
        context = "\n".join(f"[{label(d)}] {state.doc_text[d]}" for d in kept)
        prompt = PROMPT_TEMPLATE.format(context=context or "(no relevant documents)", question=q)
        prompts.append(prompt)
        nar.say(f"q{qi + 1}: {len(kept)} document(s) in the prompt"
                + (f", left out {labels(dropped)}" if dropped else "")
                + f"; about {len(tokenize(prompt))} words")
        for line in prompt.splitlines():
            nar.say(f"   | {line}")

    nar.step("D2", "Generate the answer (simulated)",
             who="A language model; here a stand-in on the coordinator.",
             what="A real language model would write an answer from the prompt. The "
                  "stand-in repeats the two top documents with their citations, to show "
                  "what information the model would have to work with.",
             real="Not part of this repository.",
             rag_box=8)
    for qi, (q, kept) in enumerate(zip(queries, contexts, strict=True)):
        if kept:
            answer = " ".join(f"{state.doc_text[d]} [{label(d)}]." for d in kept[:2])
        else:
            answer = "The retrieved documents do not answer this question."
        answers.append(answer)
        nar.say(f"q{qi + 1}: \"{q}\"")
        nar.say(f"     ANSWER: {answer}")
    return prompts, answers


def print_summary(nar: Narrator, t: Timings, nq: int) -> None:
    if not nar.on_coordinator:
        return
    nar.pause()
    print(f"\n{'=' * WIDTH}\n SUMMARY OF THIS MICRO-BATCH ({nq} question(s); printing excluded)"
          f"\n{'=' * WIDTH}")
    rows = [
        ("Stage 1  encode", "coordinator", t.encode, 0),
        ("Stage 2a broadcast", "coordinator -> workers", t.fanout, t.fanout_bytes),
        ("Stage 2b search (slowest)", "shard workers", t.search_max, 0),
        ("Stage 2c gather wait", "workers -> coordinator", t.gather_wait, t.gather_bytes),
        ("Stage 3  merge", "coordinator", t.merge, 0),
        ("Stage 4  rerank (BM25)", "coordinator", t.rerank, 0),
    ]
    print(f"   {'stage':<27}{'where':<24}{'time (ms)':>10}{'MPI bytes':>12}")
    for name, where, seconds, nbytes in rows:
        shown = f"{nbytes:,}" if nbytes else "-"
        print(f"   {name:<27}{where:<24}{seconds * 1e3:>10.3f}{shown:>12}")
    # The pipelined schedule groups the work into these three coordinator threads.
    stage_enc, stage_mpi, stage_mr = t.encode, t.fanout + t.gather_wait, t.merge + t.rerank
    total = stage_enc + stage_mpi + stage_mr
    print(f"   {'one after another':<51}{total * 1e3:>10.3f}"
          f"{t.fanout_bytes + t.gather_bytes:>12,}")
    print(wrap("Stage 2b runs inside the Stage 2c wait, so the total counts it once.", "   "))
    print()
    print(wrap("This run did the stages one after another, like the project's --schedule "
               "sequential. The default --schedule pipelined gives the coordinator three "
               "threads that work on different micro-batches at the same time:", "   "))
    print("     Thread-1 (Enc):   [encode B1] [encode B2] [encode B3]")
    print("     Thread-2 (MPI):               [bcast+search+gather B1] [... B2]")
    print("     Thread-3 (Merg):                          [merge+rerank B1] [... B2]")
    slowest = max(stage_enc, stage_mpi, stage_mr)
    if slowest > 0:
        print(wrap(f"A batch then leaves every {slowest * 1e3:.3f} ms (the slowest stage) "
                   f"instead of every {total * 1e3:.3f} ms, at most {total / slowest:.2f}x "
                   f"faster for these toy timings. On the real system the encoder takes "
                   f"about 89% of the time, which limits this gain to 1.12x; 1.06x was "
                   f"measured.", "   "))


def message_rows(nq: int, narration: list[dict]) -> list[dict]:
    """Every project MPI message of the batch, one row per sender -> receiver pair."""
    rows = []
    for which in (0, 1):
        for r, payload in enumerate(narration, start=1):
            what, nbytes, waited = payload["received"][which]
            rows.append({"call": "bcast", "src": 0, "dst": r, "content": what.split(": ", 1)[1],
                         "bytes": nbytes, "recv_wait_s": waited})
    for r, payload in enumerate(narration, start=1):
        rows.append({"call": "gather", "src": r, "dst": 0,
                     "content": f"{nq} candidate list(s)", "bytes": payload["reply_bytes"],
                     "send_s": payload["send_s"]})
    return rows


def print_message_log(nar: Narrator, nq: int, narration: list[dict]) -> None:
    if not nar.on_coordinator:
        return
    print("\n   MPI MESSAGES IN THIS MICRO-BATCH (who sent what to whom)")
    print(f"   {'#':>3}  {'MPI call':<9}{'from':<8}{'to':<8}{'content':<34}{'bytes':>8}")
    for i, m in enumerate(message_rows(nq, narration), 1):
        print(f"   {i:>3}  {m['call']:<9}{'rank ' + str(m['src']):<8}"
              f"{'rank ' + str(m['dst']):<8}{m['content']:<34}{m['bytes']:>8,}")
    print(wrap("Bytes are counted after pickling (mpi4py's lower-case bcast/gather pack "
               "Python objects). The extra gathers this simulation uses to print the "
               "workers' results are left out: they are not part of the project's "
               "protocol. With --timeout-s > 0 the project replaces the gather by a send "
               "from each worker carrying the batch number, which rank 0 polls for with "
               "matched probes until a deadline.", "   "))


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def question_lines(cli_queries: list[str] | None) -> Iterator[list[str]]:
    """Yield groups of questions on rank 0: the --query list once, otherwise stdin lines."""
    if cli_queries:
        yield cli_queries
        return
    first = True
    while True:
        print(f"\n{'*' * WIDTH}")
        if first:
            print(" YOUR TURN: type a question, then press Enter")
            print("   example      distributed faiss search")
            print("   several      neural network models; vector database   (separate with ;)")
            print("   to finish    quit")
            print(wrap("The toy encoder only understands these words: "
                       f"{', '.join(VOCAB)}. Other words are ignored by the search "
                       "but still count for BM25.", " "))
        else:
            print(" YOUR TURN: type another question and press Enter "
                  "(several: separate with ;   to finish: quit)")
        print("*" * WIDTH)
        try:
            line = input(" question> ")
        except EOFError:
            return
        if line.strip().lower() in {"quit", "exit", "q"}:
            return
        group = [q.strip() for q in line.split(";") if q.strip()]
        if not group:
            print(" (nothing typed: write a question before pressing Enter, or type quit)")
            continue
        first = False
        yield group


def micro_batches(groups: Iterator[list[str]], size: int) -> Iterator[list[str]]:
    for group in groups:
        for start in range(0, len(group), size):
            yield group[start:start + size]


def print_intro(nar: Narrator, threads: int, mpi_batch: int) -> None:
    if not nar.on_coordinator:
        return
    n_shards = nar.comm.size - 1
    print(f"\n{'#' * WIDTH}\n#  SHARDED FAISS RETRIEVAL - STEP-BY-STEP SIMULATION\n{'#' * WIDTH}")
    print(wrap(f"{nar.comm.size} processes: 1 coordinator + {n_shards} shard workers, "
               f"{threads} OpenMP threads per worker, up to {mpi_batch} questions per "
               f"micro-batch. Toy settings: k={TOP_K} final documents, m={LOCAL_TOP_M} "
               f"candidates per shard, {NLIST} cells per shard, {NPROBE} opened per "
               f"question.", "   "))
    print("\n   WORDS USED BELOW")
    for term, meaning in GLOSSARY:
        print(textwrap.fill(meaning, WIDTH, initial_indent=f"   {term:<15}",
                            subsequent_indent=" " * 18))


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--query", action="append",
                    help="question to answer; repeat for several. Without it, questions "
                         "are read interactively.")
    ap.add_argument("--threads", type=int, default=4, help="OpenMP threads per shard worker")
    ap.add_argument("--mpi-batch", type=int, default=16,
                    help="questions per micro-batch (project default 16)")
    ap.add_argument("--step", action="store_true", help="pause for Enter after each step")
    ap.add_argument("--trace-out", type=Path, default=None,
                    help="write every batch's measurements as JSON (read by "
                         "notebooks/rag_simulation_visualized.ipynb)")
    return ap.parse_args()


def write_trace(path: Path, args: argparse.Namespace, n_ranks: int, state: RankState,
                batches: list[dict]) -> None:
    trace = {
        "n_ranks": n_ranks, "threads": args.threads, "mpi_batch": args.mpi_batch,
        "settings": {"top_k": TOP_K, "local_top_m": LOCAL_TOP_M, "nlist": NLIST,
                     "nprobe": NPROBE, "merge_threads": MERGE_THREADS},
        "cpu_layout": cpu_layout(), "placement": state.placement, "batches": batches,
    }
    path.write_text(json.dumps(trace, indent=1, default=_jsonable), encoding="utf-8")


def _jsonable(value):
    """json.dumps fallback for numpy scalars and arrays inside the trace."""
    if isinstance(value, np.generic | np.ndarray):
        return value.tolist()
    raise TypeError(f"not JSON serialisable: {type(value).__name__}")


def main() -> int:
    args = parse_args()
    comm = MPI.COMM_WORLD
    if comm.size < 2:
        print("Needs at least 2 MPI processes: 1 coordinator + 1 or more shard workers.\n"
              "  mpiexec -n 4 .venv/bin/python scalable_RAG_simulation.py")
        return 1
    if args.mpi_batch < 1:
        if comm.rank == COORDINATOR:
            print("--mpi-batch must be at least 1")
        return 1

    nar = Narrator(comm, pause_enabled=args.step)
    print_intro(nar, args.threads, args.mpi_batch)
    root = offline_build(nar, comm.size - 1)
    state = startup(nar, root, args.threads)

    nar.part("C", "ANSWERING QUESTIONS - the four stages, one micro-batch at a time",
             "Every micro-batch goes through Stage 1 encode, Stage 2 search (broadcast, "
             "search on every shard, gather), Stage 3 merge and Stage 4 re-rank. Part D "
             "then shows what a full RAG system would do with the result. The MPI "
             "messages of one micro-batch:")
    nar.block([
        "",
        "  coordinator (rank 0)                  each shard worker (ranks 1..S)",
        "  Stage 1  encode the questions         waiting in RECV",
        "  SEND bcast #1  nq  ---------------->  RECV nq  (0 means stop)",
        "  SEND bcast #2  question table ----->  RECV question table",
        "  waiting in RECV                       Stage 2b  FAISS search, OpenMP threads",
        "  RECV gather  <--------------------  SEND candidate lists",
        "  Stage 3 merge, Stage 4 rerank         waiting in RECV for the next batch",
    ])
    if nar.on_coordinator and not args.query:
        print()
        nar.note("The program now waits for you to type a question (see YOUR TURN below).")
    if nar.on_coordinator:
        traces = [answer_batch(nar, state, queries, batch_no)
                  for batch_no, queries in enumerate(
                      micro_batches(question_lines(args.query), args.mpi_batch), start=1)]
        if args.trace_out:
            write_trace(args.trace_out, args, comm.size, state, traces)
            print()
            nar.note(f"Trace written to {args.trace_out}")
        # nq = 0 stops the workers; the extra gather matches the one each worker makes
        # on stop, so all ranks issue the same sequence of collectives.
        comm.bcast(0, root=COORDINATOR)
        comm.gather(None, root=COORDINATOR)
        nar.part("", "SHUTDOWN",
                 "The coordinator broadcast nq = 0 ('stop'); every worker answered one "
                 "last gather so that all processes made the same sequence of MPI calls, "
                 "then all of them exited.")
        shutil.rmtree(root, ignore_errors=True)
    else:
        while serve_batch(comm, state):
            pass
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        traceback.print_exc()
        # A rank that fails alone would leave the others blocked in the next collective.
        MPI.COMM_WORLD.Abort(1)
