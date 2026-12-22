"""Local text embeddings. Only LLM calls need an API key."""

from __future__ import annotations

import hashlib
import re
from typing import Protocol

import numpy as np


class Embedder(Protocol):
    name: str

    def embed(self, texts: list[str]) -> np.ndarray:
        """Return one unit-length row per text."""
        ...


def _unit(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.where(norms == 0, 1, norms)


class FastEmbedder:
    """A small open model run on CPU through ONNX."""

    def __init__(self, model: str = "BAAI/bge-small-en-v1.5"):
        from fastembed import TextEmbedding

        self.name = model
        self._model = TextEmbedding(model_name=model)

    def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 384), dtype=np.float32)
        return _unit(np.array(list(self._model.embed(texts)), dtype=np.float32))


class HashEmbedder:
    """Bag-of-words hashing. Deterministic and offline: FOR TESTS ONLY."""

    name = "hash-test-only"

    def __init__(self, dim: int = 256):
        self.dim = dim

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in re.findall(r"[a-z0-9]+", text.lower()):
                digest = hashlib.md5(word.encode()).digest()
                out[row, int.from_bytes(digest[:4], "big") % self.dim] += 1
        return _unit(out)


def make_embedder(model: str) -> Embedder:
    if model == HashEmbedder.name:
        return HashEmbedder()
    return FastEmbedder(model)
