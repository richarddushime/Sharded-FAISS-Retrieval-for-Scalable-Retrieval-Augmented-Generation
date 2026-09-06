"""Observability + control-plane dashboard for the sharded FAISS RAG pipeline.

Run:
    pip install -e ".[dashboard]"
    python dashboard/app.py
    open http://127.0.0.1:5050

Historical charts (QPS vs shards, memory footprint) read real files already
on disk (results/*.jsonl, indexes/). There is no standing FAISS/MPI service
in this project, so the "live" stream is an explicitly-labelled simulation
driven by the control-plane state -- see simulator.py for exactly how.
"""
from __future__ import annotations

import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from flask import Flask, Response, jsonify, request, render_template

import control_state
from data_loader import (
    describe_corpora,
    estimate_memory_footprint_mb,
    load_history,
    load_scaling_fit,
)
from simulator import LiveSimulator, PROPOSAL_TARGETS

app = Flask(__name__)
_simulator = LiveSimulator()


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/history")
def api_history():
    return jsonify(
        {
            "runs": load_history(),
            "scaling_fit": load_scaling_fit(),
            "memory_footprint": estimate_memory_footprint_mb(),
        }
    )


@app.get("/api/corpus")
def api_corpus():
    return jsonify({"corpora": describe_corpora(), "targets": PROPOSAL_TARGETS})


@app.get("/api/control")
def api_control_get():
    return jsonify(asdict(control_state.load()))


@app.post("/api/control")
def api_control_post():
    patch = request.get_json(force=True, silent=True) or {}
    state = control_state.update(patch)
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
    app.run(host="127.0.0.1", port=5050, debug=True, threaded=True)
