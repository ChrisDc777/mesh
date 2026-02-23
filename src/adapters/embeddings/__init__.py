"""EmbeddingProvider abstract base class with built-in L2 normalisation."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod


class EmbeddingProvider(ABC):
    """Interface every embedding adapter must implement.

    Concrete subclasses override ``_embed`` and ``_embed_batch`` to return
    *raw* vectors; the public ``embed`` / ``embed_batch`` methods normalise
    them automatically so callers always receive unit-length vectors.
    """

    @property
    @abstractmethod
    def embedding_dim(self) -> int:
        """Dimensionality of the vectors produced by this provider."""

    # ------------------------------------------------------------------
    # Public API (final — do NOT override)
    # ------------------------------------------------------------------

    def embed(self, text: str) -> list[float]:
        """Embed a single text and return an L2-normalised vector."""
        raw = self._embed(text)
        return self._normalize(raw)

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of texts and return L2-normalised vectors."""
        raw_batch = self._embed_batch(texts)
        return [self._normalize(v) for v in raw_batch]

    # ------------------------------------------------------------------
    # Abstract internals — subclasses implement these
    # ------------------------------------------------------------------

    @abstractmethod
    def _embed(self, text: str) -> list[float]:
        """Return the raw (un-normalised) embedding for *text*."""

    @abstractmethod
    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Return raw embeddings for a batch of texts."""

    # ------------------------------------------------------------------
    # Normalisation helper
    # ------------------------------------------------------------------

    @staticmethod
    def _normalize(vector: list[float]) -> list[float]:
        """L2-normalise *vector* in-place and return it."""
        norm = math.sqrt(sum(x * x for x in vector))
        if norm == 0:
            return vector
        return [x / norm for x in vector]
