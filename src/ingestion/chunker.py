"""Token-aware chunk splitting."""

from __future__ import annotations

import tiktoken

from src.adapters.sources import Chunk

_enc = tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    """Return the number of cl100k_base tokens in *text*."""
    return len(_enc.encode(text))


def enforce_chunk_limit(
    chunks: list[Chunk],
    max_tokens: int = 512,
    overlap: int = 50,
) -> list[Chunk]:
    """Split any chunk that exceeds *max_tokens* with *overlap*-token overlap.

    Returns a new list — the original chunks are not mutated.
    """
    result: list[Chunk] = []

    for chunk in chunks:
        tokens = _enc.encode(chunk.content)
        if len(tokens) <= max_tokens:
            result.append(chunk)
            continue

        # Split into windows
        start = 0
        part_idx = 0
        while start < len(tokens):
            end = start + max_tokens
            window_tokens = tokens[start:end]
            window_text = _enc.decode(window_tokens)

            result.append(
                Chunk(
                    content=window_text,
                    source=chunk.source,
                    source_id=f"{chunk.source_id}::part{part_idx}",
                    visibility=chunk.visibility,
                    metadata={**chunk.metadata, "split_part": part_idx},
                )
            )

            part_idx += 1
            start = end - overlap  # overlap
            if end >= len(tokens):
                break

    return result
