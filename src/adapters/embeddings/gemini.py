"""Gemini embedding adapter (text-embedding-004)."""

from __future__ import annotations

import google.generativeai as genai

from src.adapters.embeddings import EmbeddingProvider


class GeminiEmbeddingProvider(EmbeddingProvider):
    """Google Gemini text-embedding-004 via google-generativeai SDK."""

    MODEL = "models/text-embedding-004"
    _DIM = 768  # text-embedding-004 output dim

    def __init__(self, api_key: str) -> None:
        genai.configure(api_key=api_key)

    @property
    def embedding_dim(self) -> int:
        return self._DIM

    def _embed(self, text: str) -> list[float]:
        result = genai.embed_content(model=self.MODEL, content=text)
        return result["embedding"]

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        result = genai.embed_content(model=self.MODEL, content=texts)
        return result["embedding"]
