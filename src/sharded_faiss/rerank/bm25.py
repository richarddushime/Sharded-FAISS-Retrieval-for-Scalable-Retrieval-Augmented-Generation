"""
BM25 lexical reranker — algorithmically distinct from FAISS ANN search.

ANN (Stage 2): dense cosine/inner-product distances in float32 embedding space,
               implemented via IVF cluster probing or HNSW graph traversal.
BM25 (Stage 4): sparse term-frequency × inverse-document-frequency scoring over
               tokenised text bags — entirely different data structures and math.

Running BM25 reranking in a separate thread concurrently with the next batch's
ANN search gives true task parallelism: two algorithmically unrelated operations
executing simultaneously on different query batches.
"""
from __future__ import annotations

import collections
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, field


def _tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


@dataclass
class BM25Index:
    """BM25+ reranker built from raw text metadata stored alongside FAISS shards.

    Usage:
        idx = BM25Index.build(texts, ids)          # offline, once per shard set
        reranked = idx.rerank(query, cand_ids, k)  # online, per query
    """

    _doc_tokens: list[list[str]] = field(repr=False)
    _idf: dict[str, float] = field(repr=False)
    _avg_dl: float
    _id_to_idx: dict[int, int] = field(repr=False)
    k1: float = 1.5
    b: float = 0.75

    @classmethod
    def build(
        cls,
        texts: Sequence[str],
        ids: Sequence[int],
        k1: float = 1.5,
        b: float = 0.75,
    ) -> BM25Index:
        """Build IDF table and tokenised document store from raw texts + doc ids."""
        doc_tokens = [_tokenize(t) for t in texts]
        N = len(doc_tokens)

        df: collections.Counter[str] = collections.Counter()
        for tokens in doc_tokens:
            for tok in set(tokens):
                df[tok] += 1

        # BM25+ IDF: log((N - df + 0.5) / (df + 0.5) + 1)
        idf = {
            tok: math.log((N - n + 0.5) / (n + 0.5) + 1.0)
            for tok, n in df.items()
        }
        avg_dl = sum(len(t) for t in doc_tokens) / max(1, N)
        id_to_idx = {int(doc_id): i for i, doc_id in enumerate(ids)}
        return cls(
            _doc_tokens=doc_tokens,
            _idf=idf,
            _avg_dl=avg_dl,
            _id_to_idx=id_to_idx,
            k1=k1,
            b=b,
        )

    def _score_doc(self, query_tokens: list[str], doc_idx: int) -> float:
        tokens = self._doc_tokens[doc_idx]
        dl = len(tokens)
        tf: collections.Counter[str] = collections.Counter(tokens)
        score = 0.0
        for tok in query_tokens:
            idf_val = self._idf.get(tok, 0.0)
            if idf_val == 0.0:
                continue
            f = tf.get(tok, 0)
            denom = f + self.k1 * (1.0 - self.b + self.b * dl / max(self._avg_dl, 1.0))
            score += idf_val * (f * (self.k1 + 1.0)) / max(denom, 1e-9)
        return score

    def rerank(
        self,
        query: str,
        candidate_ids: Sequence[int],
        top_k: int,
    ) -> list[int]:
        """Re-order candidate_ids by BM25 score; return up to top_k doc ids."""
        q_tokens = _tokenize(query)
        scored: list[tuple[float, int]] = []
        for doc_id in candidate_ids:
            idx = self._id_to_idx.get(int(doc_id))
            if idx is None:
                continue
            scored.append((self._score_doc(q_tokens, idx), int(doc_id)))
        scored.sort(reverse=True)
        return [did for _, did in scored[:top_k]]

    def score_batch(
        self,
        query: str,
        candidate_ids: Sequence[int],
    ) -> list[tuple[float, int]]:
        """Return (score, doc_id) pairs sorted descending — useful for fusion."""
        q_tokens = _tokenize(query)
        scored: list[tuple[float, int]] = []
        for doc_id in candidate_ids:
            idx = self._id_to_idx.get(int(doc_id))
            if idx is None:
                continue
            scored.append((self._score_doc(q_tokens, idx), int(doc_id)))
        scored.sort(reverse=True)
        return scored
