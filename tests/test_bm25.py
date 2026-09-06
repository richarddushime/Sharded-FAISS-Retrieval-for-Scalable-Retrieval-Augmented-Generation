"""Stage 4 (BM25 lexical rerank).

BM25 is the project's "algorithmically distinct task" — the thing that makes the
pipeline task-parallel rather than four flavours of the same ANN op. These tests
pin its ranking semantics so a refactor cannot quietly turn it into a no-op
pass-through, which would still produce plausible timings.
"""
from __future__ import annotations

import math

import pytest

from sharded_faiss.rerank.bm25 import BM25Index, _tokenize

DOCS = [
    "mpi collective communication over infiniband",
    "openmp shared memory thread parallelism",
    "faiss approximate nearest neighbour vector search",
    "retrieval augmented generation with vector search",
    "a completely unrelated document about gardening",
]
IDS = [10, 11, 12, 13, 14]


@pytest.fixture
def bm25() -> BM25Index:
    return BM25Index.build(DOCS, IDS)


def test_tokenizer_lowercases_and_splits_on_non_word() -> None:
    assert _tokenize("MPI, OpenMP; faiss-cpu!") == ["mpi", "openmp", "faiss", "cpu"]


def test_exact_term_match_ranks_first(bm25: BM25Index) -> None:
    assert bm25.rerank("gardening", IDS, top_k=1) == [14]


def test_rerank_reorders_rather_than_preserving_input_order(bm25: BM25Index) -> None:
    """If rerank were a pass-through, Stage 4 would contribute nothing."""
    assert bm25.rerank("openmp thread parallelism", IDS, top_k=5)[0] == 11


def test_rerank_respects_top_k(bm25: BM25Index) -> None:
    assert len(bm25.rerank("vector search", IDS, top_k=2)) == 2


def test_unknown_candidate_ids_are_skipped_not_fatal(bm25: BM25Index) -> None:
    """Shard candidate lists can carry ids this BM25 store never indexed."""
    out = bm25.rerank("vector search", [12, 999, 13], top_k=5)
    assert 999 not in out and set(out) <= {12, 13}


def test_query_with_no_matching_terms_returns_candidates_without_crashing(
    bm25: BM25Index,
) -> None:
    out = bm25.rerank("zzzz qqqq", IDS, top_k=3)
    assert len(out) == 3 and set(out) <= set(IDS)


def test_scores_are_sorted_descending(bm25: BM25Index) -> None:
    scored = bm25.score_batch("vector search", IDS)
    assert [s for s, _ in scored] == sorted((s for s, _ in scored), reverse=True)


def test_rare_terms_outscore_ubiquitous_ones() -> None:
    """IDF must actually discriminate: a term in every document carries no signal."""
    docs = ["common rare_a", "common rare_b", "common rare_c", "common rare_d"]
    idx = BM25Index.build(docs, [0, 1, 2, 3])
    common_spread = [s for s, _ in idx.score_batch("common", [0, 1, 2, 3])]
    rare_top = idx.score_batch("rare_a", [0, 1, 2, 3])[0]
    assert rare_top[1] == 0
    assert rare_top[0] > max(common_spread)


def test_length_normalisation_prefers_the_shorter_document() -> None:
    """b>0 means a hit in a short document should beat the same hit buried in a
    long one — the defining behaviour of BM25 over raw TF."""
    idx = BM25Index.build(["mpi", "mpi " + " ".join(f"pad{i}" for i in range(200))], [0, 1])
    scores = dict((doc, s) for s, doc in idx.score_batch("mpi", [0, 1]))
    assert scores[0] > scores[1]


def test_idf_formula_matches_bm25_plus_definition() -> None:
    """Guards the exact IDF variant; a silent switch would shift every score."""
    idx = BM25Index.build(["alpha beta", "beta gamma"], [0, 1])
    n_docs, df_beta = 2, 2
    expected = math.log((n_docs - df_beta + 0.5) / (df_beta + 0.5) + 1.0)
    assert idx._idf["beta"] == pytest.approx(expected)
