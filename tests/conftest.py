"""Shared fixtures.

Every test here is offline and model-free: embeddings are seeded random unit
vectors, so the suite needs neither network access nor a model download. Behaviour
that needs the real encoder is exercised by the experiment tier (experiments/,
scripts/reproduce_all.sh).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

# scripts/ holds the benchmark drivers (fit_scaling_law, bench harness). They are
# runnable scripts rather than an installed package, so make them importable.
sys.path.insert(0, str(REPO_ROOT / "scripts"))


@pytest.fixture(scope="session")
def rng() -> np.random.Generator:
    return np.random.default_rng(20260903)


def unit_vectors(n: int, dim: int, seed: int = 0) -> np.ndarray:
    """Row-normalised float32 vectors, so inner product == cosine similarity."""
    g = np.random.default_rng(seed)
    v = g.standard_normal((n, dim)).astype(np.float32)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    return v


@pytest.fixture
def corpus_vectors() -> np.ndarray:
    return unit_vectors(512, 32, seed=1)


@pytest.fixture
def query_vectors() -> np.ndarray:
    return unit_vectors(16, 32, seed=2)
