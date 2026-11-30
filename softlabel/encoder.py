"""Sentence encoder: a multilingual XLM-RoBERTa-based embedding model run with llama.cpp.

The encoder is frozen. We only train a small classifier head on top of its vectors,
which keeps training fast on a laptop CPU and easy to explain.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Protocol

import numpy as np

DEFAULT_MODEL = os.environ.get(
    "SOFTLABEL_ENCODER", "models/granite-embedding-multilingual-278m-f16.gguf"
)


class Encoder(Protocol):
    dim: int

    def encode(self, texts: list[str]) -> np.ndarray: ...


def _normalize(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.clip(norms, 1e-12, None)


class LlamaCppEncoder:
    """Granite-Embedding-Multilingual (278M, XLM-R architecture) in GGUF format."""

    def __init__(self, path: str | Path = DEFAULT_MODEL, n_threads: int | None = None):
        from llama_cpp import Llama  # imported lazily so tests don't need the model

        self.path = str(path)
        self._model = Llama(
            self.path,
            embedding=True,
            n_ctx=512,
            n_batch=512,
            n_ubatch=512,
            n_threads=n_threads or os.cpu_count(),
            verbose=False,
        )
        self.dim = self._model.n_embd()

    def encode(self, texts: list[str]) -> np.ndarray:
        # One text per call: llama.cpp's multi-sequence batching fails for this encoder.
        # Texts longer than the 512-token context are truncated by tokens.
        out = []
        for t in texts:
            tokens = self._model.tokenize(t.encode("utf-8"), add_bos=True)[:510]
            text = self._model.detokenize(tokens).decode("utf-8", errors="ignore") if len(tokens) == 510 else t
            out.append(self._model.embed(text))
        return _normalize(np.asarray(out, dtype=np.float32))


class HashingEncoder:
    """Deterministic bag-of-words hashing encoder. Used in tests (no model download)."""

    def __init__(self, dim: int = 256):
        self.dim = dim

    def encode(self, texts: list[str]) -> np.ndarray:
        import zlib

        x = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in t.lower().split():
                x[i, zlib.crc32(w.encode()) % self.dim] += 1.0
        return _normalize(x + 1e-6)
