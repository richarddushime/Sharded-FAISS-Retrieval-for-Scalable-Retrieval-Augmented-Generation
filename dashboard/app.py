"""Observability + control-plane dashboard for the sharded FAISS RAG pipeline.

Run:
    pip install -e ".[dashboard]"
    python dashboard/app.py
    open http://127.0.0.1:5050

Historical charts (QPS vs shards, memory footprint) read real files already
on disk (results/raw/, indexes/). There is no standing FAISS/MPI service
in this project, so the "live" stream is an explicitly-labelled simulation
driven by the control-plane state -- see simulator.py for exactly how. The
pipeline walkthrough replays notebooks/scalable_RAG_simulation.py's steps on
its toy corpus -- see walkthrough.py.
"""
from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import control_state
import metrics
import mpi_run
from data_loader import (
    describe_corpora,
    estimate_memory_footprint_mb,
    load_shard_sweep,
    unbuilt_index_datasets,
)
from flask import Flask, Response, jsonify, render_template, request
from simulator import PROPOSAL_TARGETS, LiveSimulator
from walkthrough import clean_params, run_walkthrough

app = Flask(__name__)
_simulator = LiveSimulator()


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/history")
def api_history():
    return jsonify(
        {
            "shard_sweep": load_shard_sweep(),
            "memory_footprint": estimate_memory_footprint_mb(),
            "memory_unbuilt": unbuilt_index_datasets(),
        }
    )


@app.get("/api/corpus")
def api_corpus():
    return jsonify({"corpora": describe_corpora(), "targets": PROPOSAL_TARGETS})


@app.get("/api/walkthrough")
def api_walkthrough():
    try:
        question, shards, nprobe = clean_params(
            request.args.get("q"),
            request.args.get("shards", 3),
            request.args.get("nprobe", 1),
        )
    except ValueError:
        return jsonify({"error": "shards and nprobe must be integers"}), 400
    return jsonify(run_walkthrough(question, shards, nprobe))


def _require_json():
    """415 unless the request declares a JSON body.

    A cross-site page can send text/plain form posts to 127.0.0.1 without a CORS
    preflight; insisting on application/json makes the browser preflight (which this
    server does not answer), so only this page can start runs.
    """
    if not request.is_json:
        return jsonify({"error": "Content-Type must be application/json"}), 415
    return None


@app.post("/api/walkthrough/mpi")
def api_walkthrough_mpi():
    if (rejected := _require_json()) is not None:
        return rejected
    body = request.get_json(silent=True) or {}
    try:
        questions, shards, threads, batch = mpi_run.clean_mpi_params(
            body.get("q"), body.get("shards", 3), body.get("threads", 4), body.get("mpi_batch", 2))
    except (TypeError, ValueError):
        return jsonify({"error": "shards, threads and mpi_batch must be integers"}), 400
    try:
        return jsonify(mpi_run.run_simulation(questions, shards, threads, batch))
    except mpi_run.Busy as exc:
        return jsonify({"error": str(exc)}), 409
    except mpi_run.MPIUnavailable as exc:
        return jsonify({"error": str(exc)}), 503
    except mpi_run.RunFailed as exc:
        return jsonify({"error": str(exc)}), 500


@app.get("/api/metrics")
def api_metrics():
    return jsonify(metrics.all_metrics())


@app.post("/api/metrics/live")
def api_metrics_live():
    if (rejected := _require_json()) is not None:
        return rejected
    try:
        return jsonify(metrics.live_recall())
    except metrics.Busy as exc:
        return jsonify({"error": str(exc)}), 409


@app.get("/api/control")
def api_control_get():
    return jsonify(asdict(control_state.load()))


@app.post("/api/control")
def api_control_post():
    if (rejected := _require_json()) is not None:
        return rejected
    patch = request.get_json(silent=True)
    if not isinstance(patch, dict):
        return jsonify({"error": "body must be a JSON object"}), 400
    try:
        state = control_state.update(patch)
    except (TypeError, ValueError) as exc:
        return jsonify({"error": f"invalid control value: {exc}"}), 400
    return jsonify(asdict(state))


@app.get("/api/live/stream")
def api_live_stream():
    def gen():
        while True:
            state = control_state.load()
            tick = _simulator.tick(state)
            yield f"data: {json.dumps(asdict(tick))}\n\n"
            time.sleep(1.0)

    return Response(gen(), mimetype="text/event-stream")


if __name__ == "__main__":
    # Werkzeug's debugger can run arbitrary code from the browser, so it is opt-in.
    app.run(host="127.0.0.1", port=5050, debug=os.environ.get("FLASK_DEBUG") == "1",
            threaded=True)
