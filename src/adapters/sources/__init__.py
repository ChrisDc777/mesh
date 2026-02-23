"""DataSource abstract base class and shared Chunk model."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Literal

from pydantic import BaseModel


class Chunk(BaseModel):
    """A single chunk of content ready for embedding and storage."""

    content: str
    source: str  # e.g. "github", "local"
    source_id: str  # e.g. repo name, file path
    visibility: Literal["public", "private"] = "private"
    metadata: dict[str, Any] = {}


class DataSource(ABC):
    """Interface every data-source adapter must implement."""

    @abstractmethod
    def pull(self) -> list[Chunk]:
        """Fetch and pre-chunk all content from this source.

        Chunks may exceed MAX_CHUNK_TOKENS — the ingestion layer handles
        further splitting.
        """
