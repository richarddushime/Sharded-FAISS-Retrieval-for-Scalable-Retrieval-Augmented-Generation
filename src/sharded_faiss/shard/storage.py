from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class ShardStore:
    shard_dir: Path

    @property
    def vectors_path(self) -> Path:
        return self.shard_dir / "vectors.npy"

    @property
    def ids_path(self) -> Path:
        return self.shard_dir / "ids.npy"

    @property
    def meta_path(self) -> Path:
        return self.shard_dir / "meta.jsonl"

    def write(self, ids: np.ndarray, vectors: np.ndarray, meta_rows: list[dict[str, Any]]) -> None:
        self.shard_dir.mkdir(parents=True, exist_ok=True)
        np.save(self.ids_path, ids.astype(np.int64, copy=False))
        np.save(self.vectors_path, vectors.astype(np.float32, copy=False))
        with self.meta_path.open("w", encoding="utf-8") as f:
            for r in meta_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    def load_ids_vectors(self) -> tuple[np.ndarray, np.ndarray]:
        ids = np.load(self.ids_path)
        vecs = np.load(self.vectors_path)
        return ids, vecs

