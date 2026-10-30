"""check_shard_correctness.py — end-to-end sharded-vs-exhaustive recall check.

Validates claim C1 of ARTIFACT.md (sharding is lossless) on a real corpus and real
embeddings: it loads the shard payloads into one exhaustive index and compares its
top-k with the merged sharded top-k. The equality holds only for exact (Flat) shard
indexes; on IVF shards, such as indexes/scifact/s4, a mismatch measures ANN
approximation rather than sharding.

This is the experiment-tier counterpart to tests/test_sharded_equivalence.py,
which proves the same property on synthetic vectors in milliseconds and without
a model download. Run this once per built index set; run the pytest version on
every commit.

    python scripts/build_index.py --input-jsonl data/scifact.jsonl --out indexes/scifact_flat/s4 \
        --shards 4 --index-kind flat
    python scripts/check_shard_correctness.py --index-root indexes/scifact_flat/s4 --shards 4
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from sharded_faiss.config import IndexConfig
from sharded_faiss.embed.encoder import Encoder
from sharded_faiss.index.faiss_factory import build_index, load_index
from sharded_faiss.index.search import search_topk
from sharded_faiss.merge.topk import CandidateList, merge_topk
from sharded_faiss.shard.storage import ShardStore


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index-root", type=Path, required=True)
    ap.add_argument("--shards", type=int, required=True)
    ap.add_argument("--model", type=str, default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--m", type=int, default=50)
    ap.add_argument("--queries", type=int, default=25)
    ap.add_argument("--seed", type=int, default=123)
    args = ap.parse_args()

    encoder = Encoder(model_name=args.model)
    shard_indexes = []
    all_ids = []
    all_vecs = []
    for sid in range(args.shards):
        shard_dir = args.index_root / f"shard_{sid:04d}"
        shard_indexes.append(load_index(shard_dir / "faiss.index"))
        store = ShardStore(shard_dir=shard_dir)
        ids, vecs = store.load_ids_vectors()
        all_ids.append(ids)
        all_vecs.append(vecs)

    gold_ids = np.concatenate(all_ids, axis=0).astype(np.int64, copy=False)
    gold_vecs = np.concatenate(all_vecs, axis=0).astype(np.float32, copy=False)
    gold_cfg = IndexConfig(
        kind="flat", dim=int(gold_vecs.shape[1]), metric="ip"
    )
    gold = build_index(gold_cfg, gold_vecs, ids=gold_ids)

    meta0 = (args.index_root / "shard_0000" / "meta.jsonl").read_text(encoding="utf-8").splitlines()
    rng = np.random.default_rng(args.seed)
    q_lines = rng.choice(meta0, size=min(args.queries, len(meta0)), replace=False)
    queries = [json.loads(line)["text"] for line in q_lines]
    q_vecs = encoder.encode_texts(queries, batch_size=args.batch_size)

    for qi in range(q_vecs.shape[0]):
        qv = q_vecs[qi]
        cand_lists = []
        for sidx in shard_indexes:
            sr = search_topk(sidx, qv, args.m)
            cand_lists.append(CandidateList(ids=sr.ids, scores=sr.scores))
        merged = merge_topk(cand_lists, args.k)
        gold_docids = search_topk(gold, qv, args.k).ids

        if set(map(int, merged.ids)) != set(map(int, gold_docids)):
            raise SystemExit(
                f"Mismatch at query {qi}: merged != gold\nmerged={merged.ids.tolist()}\ngold={gold_docids.tolist()}"
            )

    print(f"OK: {q_vecs.shape[0]} queries matched gold top-{args.k} (with m={args.m}).")


if __name__ == "__main__":
    main()

