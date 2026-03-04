"""Query-related Pydantic models."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel


class SourceRef(BaseModel):
    source: str
    source_id: str
    visibility: Literal["public", "private"]
    updated_at: str
    section: str | None = None
    source_url: str | None = None


class QueryResult(BaseModel):
    answer: str
    sources: list[SourceRef]
    effective_visibility: Literal["public", "all"]
    chunks_used: int
    chunks_found: int
