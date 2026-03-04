"""Two-phase chunker: structural (H1/H2) split → semantic (semchunk) split."""

from __future__ import annotations

import re
from typing import Any, Literal

import semchunk
import tiktoken
from markdown_it import MarkdownIt

from adapters.sources import Chunk

_enc = tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    """Return the number of cl100k_base tokens in *text*."""
    return len(_enc.encode(text))


def _token_counter(text: str) -> int:
    """Token counter callable for semchunk."""
    return len(_enc.encode(text))


# -----------------------------------------------------------------------
# Phase 1 — structural split by H1/H2 headings
# -----------------------------------------------------------------------

def _structural_split(text: str) -> list[tuple[str | None, str]]:
    """Split *text* into (heading, body) tuples by H1/H2 headings.

    For plain text with no markdown headings the whole text is returned as
    one section with heading=None.
    """
    md = MarkdownIt()
    tokens = md.parse(text)
    lines = text.split("\n")

    # Collect H1/H2 cut points
    cut_points: list[tuple[int, str]] = []  # (line_no, heading_text)
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if (
            tok.type == "heading_open"
            and tok.tag in ("h1", "h2")
            and tok.map is not None
        ):
            # The next inline token holds the heading text
            heading_text = ""
            if i + 1 < len(tokens) and tokens[i + 1].type == "inline":
                heading_text = tokens[i + 1].content
            cut_points.append((tok.map[0], heading_text))
        i += 1

    if not cut_points:
        return [(None, text)]

    sections: list[tuple[str | None, str]] = []

    # Content before the first heading (if any)
    if cut_points[0][0] > 0:
        pre = "\n".join(lines[: cut_points[0][0]]).strip()
        if pre:
            sections.append((None, pre))

    for idx, (line_no, heading) in enumerate(cut_points):
        end = cut_points[idx + 1][0] if idx + 1 < len(cut_points) else len(lines)
        body = "\n".join(lines[line_no:end]).strip()
        if body:
            sections.append((heading or None, body))

    return sections


# -----------------------------------------------------------------------
# Phase 2 — semantic split via semchunk
# -----------------------------------------------------------------------

def _semantic_split(text: str, max_tokens: int) -> list[str]:
    """Split *text* into semantically coherent sub-chunks capped at *max_tokens*."""
    if count_tokens(text) <= max_tokens:
        return [text]

    chunker = semchunk.chunkerify(_token_counter, chunk_size=max_tokens)
    result = chunker(text)
    return result if result else [text]


# -----------------------------------------------------------------------
# Public API
# -----------------------------------------------------------------------

def chunk(
    text: str,
    source: str,
    source_id: str,
    visibility: Literal["public", "private"] = "private",
    metadata: dict[str, Any] | None = None,
    max_tokens: int = 512,
) -> list[Chunk]:
    """Two-phase chunker used by all source adapters.

    Phase 1: structural split by H1/H2 headings.
    Phase 2: semantic split within each section via semchunk.

    Each resulting Chunk carries `section` in its metadata.
    """
    base_meta = metadata or {}
    chunks: list[Chunk] = []

    sections = _structural_split(text)

    for section_heading, section_body in sections:
        sub_chunks = _semantic_split(section_body, max_tokens)

        for part_idx, sub_text in enumerate(sub_chunks):
            if not sub_text.strip():
                continue

            chunk_source_id = (
                f"{source_id}::s{len(chunks)}"
                if len(sub_chunks) > 1 or len(sections) > 1
                else source_id
            )

            chunks.append(
                Chunk(
                    content=sub_text,
                    source=source,
                    source_id=chunk_source_id,
                    visibility=visibility,
                    metadata={
                        **base_meta,
                        "section": section_heading,
                    },
                )
            )

    return chunks if chunks else [
        Chunk(
            content=text,
            source=source,
            source_id=source_id,
            visibility=visibility,
            metadata={**base_meta, "section": None},
        )
    ]


def enforce_chunk_limit(
    chunks: list[Chunk],
    max_tokens: int = 512,
    overlap: int = 50,
) -> list[Chunk]:
    """Safety-net fallback: split any chunk that still exceeds *max_tokens*.

    This should rarely trigger now that the primary `chunk()` function
    uses semchunk, but it's kept as a hard guarantee.
    """
    result: list[Chunk] = []

    for c in chunks:
        tokens = _enc.encode(c.content)
        if len(tokens) <= max_tokens:
            result.append(c)
            continue

        start = 0
        part_idx = 0
        while start < len(tokens):
            end = start + max_tokens
            window_tokens = tokens[start:end]
            window_text = _enc.decode(window_tokens)

            result.append(
                Chunk(
                    content=window_text,
                    source=c.source,
                    source_id=f"{c.source_id}::part{part_idx}",
                    visibility=c.visibility,
                    metadata={**c.metadata, "split_part": part_idx},
                )
            )

            part_idx += 1
            start = end - overlap
            if end >= len(tokens):
                break

    return result
