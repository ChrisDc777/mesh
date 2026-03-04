"""VectorDB abstract base class."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Literal


class VectorDB(ABC):
    """Interface every vector-database adapter must implement."""

    @abstractmethod
    def initialize(self) -> None:
        """Create tables / indexes if they don't exist."""

    @abstractmethod
    def upsert_chunks(self, chunks: list[dict[str, Any]]) -> dict[str, int]:
        """Insert or update chunks.

        Each chunk dict has keys:
            id, content, embedding, source, source_id,
            visibility, metadata, updated_at

        Returns {"added": N, "updated": N, "skipped": N}.
        """

    @abstractmethod
    def search(
        self,
        embedding: list[float],
        top_k: int = 10,
        visibility: Literal["public", "all"] = "public",
    ) -> list[dict[str, Any]]:
        """Return the top-k most similar chunks.

        Each result dict has at minimum:
            id, content, source, source_id, visibility, metadata,
            updated_at, score
        """

    @abstractmethod
    def get_stored_embedding_dim(self) -> int | None:
        """Return the embedding_dim stored in db_meta, or None."""

    @abstractmethod
    def set_embedding_dim(self, dim: int) -> None:
        """Write embedding_dim to db_meta (first-time only)."""

    @abstractmethod
    def get_chunk_hashes(self, source: str) -> dict[str, str]:
        """Return {source_id: content_hash} for all chunks from *source*.

        Used by the ingestion layer to decide add / update / skip.
        """

    @abstractmethod
    def delete_by_source_id(self, source: str, source_id: str) -> int:
        """Delete all chunks matching *source* + *source_id*.

        Also removes corresponding entries from the vector index.
        Returns the number of chunks deleted.
        """

    @abstractmethod
    def delete_by_source(self, source: str) -> int:
        """Delete ALL chunks from *source*.

        Also removes corresponding entries from the vector index.
        Returns the number of chunks deleted.
        """

    @abstractmethod
    def get_chunk_ids_for_source(self, source: str) -> dict[str, set[str]]:
        """Return {source_id: {chunk_id, ...}} for all chunks from *source*.

        Used by the ingestion layer for stale chunk detection.
        """
