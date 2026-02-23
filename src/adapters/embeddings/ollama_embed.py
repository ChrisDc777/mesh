"""Ollama embedding adapter."""

from __future__ import annotations

import ollama as ollama_sdk

from src.adapters.embeddings import EmbeddingProvider


class OllamaEmbeddingProvider(EmbeddingProvider):
    """Embedding via a local Ollama instance."""

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "nomic-embed-text",
    ) -> None:
        self._model = model
        self._client = ollama_sdk.Client(host=base_url)
        # Determine dim by embedding a probe string
        probe = self._client.embed(model=self._model, input="dim probe")
        self._dim = len(probe["embeddings"][0])

    @property
    def embedding_dim(self) -> int:
        return self._dim

    def _embed(self, text: str) -> list[float]:
        resp = self._client.embed(model=self._model, input=text)
        return resp["embeddings"][0]

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        resp = self._client.embed(model=self._model, input=texts)
        return resp["embeddings"]
