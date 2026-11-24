"""Guards the dashboard walkthrough against drift from the simulation script.

dashboard/walkthrough.py parses its toy corpus and parameters out of
notebooks/scalable_RAG_simulation.py and replays the script's steps in-process.
The expected values below are what the script itself produced under
`mpiexec -n 4 ... --query "distributed faiss search" --trace-out`.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "dashboard"))
walkthrough = pytest.importorskip("walkthrough")


def _steps(result: dict) -> dict:
    return {s["code"]: s["data"] for s in result["steps"]}


def test_script_constants_are_parseable() -> None:
    cfg = walkthrough.toy_setup()
    assert len(cfg["VOCAB"]) == 12
    assert len(cfg["CORPUS"]) == 9
    assert cfg["TOP_K"] >= cfg["LOCAL_TOP_M"] >= 1


def test_matches_mpi_run_of_the_script() -> None:
    steps = _steps(walkthrough.run_walkthrough("distributed faiss search", 3, 1))
    assert [s["cells"] for s in steps["A4"]["shards"]] == [
        [[6], [3, 9]], [[4, 7], [1]], [[5, 8], [2]],
    ]
    assert [s["opened"] for s in steps["C4"]["shards"]] == [[1], [0], [1]]
    assert [h["id"] for h in steps["C6"]["merged"]] == [3, 7, 9, 4]
    assert [r["id"] for r in steps["C7"]["rows"]] == [7, 3, 9, 4]
    assert steps["C8"]["truth"] == [3, 7, 4, 9]
    assert steps["C8"]["recall"] == 1.0
    assert [m["bytes"] for m in steps["C3"]["messages"]] == [5, 177]
    assert [r["bytes"] for r in steps["C5"]["replies"]] == [281, 281, 281]


def test_unknown_words_give_a_zero_vector() -> None:
    steps = _steps(walkthrough.run_walkthrough("hello world", 2, 1))
    assert steps["C2"]["all_zero"] is True
    assert steps["C2"]["unknown"] == ["hello", "world"]


def test_params_are_clamped_and_validated() -> None:
    q, shards, nprobe = walkthrough.clean_params("  " + "x" * 500, 99, -3)
    assert len(q) == walkthrough.MAX_QUESTION_CHARS
    assert shards == walkthrough.MAX_SHARDS
    assert nprobe == 1
    assert walkthrough.clean_params("", 3, 1)[0] == walkthrough.DEFAULT_QUESTION
    with pytest.raises(ValueError):
        walkthrough.clean_params("q", "x", 1)


def test_every_shard_count_runs() -> None:
    for shards in range(1, walkthrough.MAX_SHARDS + 1):
        for nprobe in (1, 2):
            steps = _steps(walkthrough.run_walkthrough("vector search", shards, nprobe))
            assert len(steps["C4"]["shards"]) == shards
            assert 0.0 <= steps["C8"]["recall"] <= 1.0
