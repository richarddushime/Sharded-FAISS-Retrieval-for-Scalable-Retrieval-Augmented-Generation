"""Runs notebooks/scalable_RAG_simulation.py under a real mpiexec for the dashboard.

The script's --trace-out JSON carries what only a real MPI run can measure: each
rank's PID and OpenMP pool, OS thread counts, every message's size and wait, and
per-stage times per micro-batch. Its stdout is the full narrated walkthrough.

One run at a time: a run starts S+1 processes with up to `threads` OpenMP threads
each, and concurrent runs would distort each other's timings.
"""
from __future__ import annotations

import json
import math
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from walkthrough import MAX_SHARDS, SIM_SCRIPT, split_questions

REPO_ROOT = Path(__file__).resolve().parent.parent
TIMEOUT_S = 120
ALLOWED_THREADS = (1, 2, 4)
ALLOWED_BATCH = (1, 2, 4, 16)

_lock = threading.Lock()


class MPIUnavailable(RuntimeError):
    """mpiexec is not installed or not on PATH."""


class Busy(RuntimeError):
    """Another MPI run is in progress."""


class RunFailed(RuntimeError):
    """The simulation exited non-zero, timed out, or wrote no trace."""


def json_safe(value: Any) -> Any:
    """Copy of a parsed trace with NaN/inf replaced by None.

    The script marks FAISS padding slots (a shard with fewer than m documents) with
    NaN scores; Python's json writes those as bare NaN tokens, which JSON.parse in
    the browser rejects.
    """
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [json_safe(v) for v in value]
    return value


def clean_mpi_params(questions: Any, shards: Any, threads: Any, mpi_batch: Any
                     ) -> tuple[list[str], int, int, int]:
    """Validated run parameters; raises ValueError on non-integer input."""
    qs = split_questions(str(questions or ""))
    n_shards = max(1, min(MAX_SHARDS, int(shards)))
    n_threads = int(threads) if int(threads) in ALLOWED_THREADS else ALLOWED_THREADS[-1]
    batch = int(mpi_batch) if int(mpi_batch) in ALLOWED_BATCH else 2
    return qs, n_shards, n_threads, batch


def run_simulation(questions: list[str], n_shards: int, threads: int, mpi_batch: int
                   ) -> dict[str, Any]:
    """Run the script with 1 coordinator + n_shards workers; inputs from clean_mpi_params()."""
    mpiexec = shutil.which("mpiexec") or shutil.which("mpirun")
    if mpiexec is None:
        raise MPIUnavailable("mpiexec not found on PATH (install Open MPI)")
    if not _lock.acquire(blocking=False):
        raise Busy("an MPI run is already in progress")
    try:
        with tempfile.TemporaryDirectory(prefix="rag_sim_trace_") as tmp:
            trace_path = Path(tmp) / "trace.json"
            # "--query=<text>" keeps a question that starts with "-" from being
            # parsed as an option by argparse.
            # --oversubscribe: Open MPI allots one slot per core, so a small machine
            # such as a CI runner otherwise refuses the S + 1 ranks.
            args = ["--oversubscribe", "-n", str(n_shards + 1), sys.executable, str(SIM_SCRIPT),
                    "--threads", str(threads), "--mpi-batch", str(mpi_batch),
                    "--trace-out", str(trace_path)] + [f"--query={q}" for q in questions]
            t0 = time.perf_counter()
            # Own process group, so a timeout can kill mpiexec and every rank it started.
            proc = subprocess.Popen([mpiexec, *args], cwd=REPO_ROOT, stdin=subprocess.DEVNULL,
                                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                    start_new_session=True)
            try:
                stdout, stderr = proc.communicate(timeout=TIMEOUT_S)
            except subprocess.TimeoutExpired as exc:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.communicate()
                raise RunFailed(f"timed out after {TIMEOUT_S} s") from exc
            wall_s = time.perf_counter() - t0
            if proc.returncode != 0 or not trace_path.exists():
                tail = (stderr or stdout or "").strip()[-1500:]
                raise RunFailed(f"exit code {proc.returncode}: {tail}")
            trace = json_safe(json.loads(trace_path.read_text(encoding="utf-8")))
    finally:
        _lock.release()
    shown = ["mpiexec", "--oversubscribe", "-n", str(n_shards + 1), "python",
             str(SIM_SCRIPT.relative_to(REPO_ROOT)), "--threads", str(threads),
             "--mpi-batch", str(mpi_batch), *(f'--query "{q}"' for q in questions),
             "--trace-out", "trace.json"]
    return {"trace": trace, "narration": stdout, "command": " ".join(shown),
            "wall_s": wall_s}
