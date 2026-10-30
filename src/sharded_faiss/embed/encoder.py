"""Query and corpus embedding, Stage 1 of the query pipeline (see PipelineConfig).

In the online pipeline the encoder runs on its own coordinator thread while Stage 2
searches the previous micro-batch. The model loads lazily, so callers that time
encoding must encode one batch first to keep the load out of the timed window.
"""
from __future__ import annotations

import os
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class Encoder:
    model_name: str
    device: str | None = None
    cache_dir: Path | None = None
    _model: object | None = field(default=None, init=False, repr=False)

    def _lazy_model(self):
        from sentence_transformers import SentenceTransformer

        cache_dir = self.cache_dir or (Path.cwd() / ".cache" / "huggingface")
        cache_dir.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("HF_HOME", str(cache_dir))
        os.environ.setdefault("TRANSFORMERS_CACHE", str(cache_dir / "transformers"))
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        if self._model is None:
            self._model = SentenceTransformer(
                self.model_name, device=self.device, cache_folder=str(cache_dir)
            )
        return self._model

    @property
    def resolved_device(self) -> str:
        """Device the model actually runs on; with device=None sentence-transformers
        picks it (the Apple GPU, "mps", on the reference machine). Loads the model."""
        return str(self._lazy_model().device)

    def encode_texts(self, texts: Iterable[str], batch_size: int = 64) -> np.ndarray:
        model = self._lazy_model()
        emb = model.encode(
            list(texts),
            batch_size=batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return np.asarray(emb, dtype=np.float32)

