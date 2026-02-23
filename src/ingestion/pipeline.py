"""Ingestion pipeline — pull → chunk → embed → upsert."""

from __future__ import annotations

import hashlib
import logging
from datetime import datetime, timezone

from src.adapters.db import VectorDB
from src.adapters.embeddings import EmbeddingProvider
from src.adapters.sources import Chunk, DataSource
from src.ingestion.chunker import enforce_chunk_limit

logger = logging.getLogger(__name__)


def _content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def ingest(
    source: DataSource,
    embedding_provider: EmbeddingProvider,
    db: VectorDB,
    max_chunk_tokens: int = 512,
    batch_size: int = 64,
) -> dict[str, int]:
    """Run the full ingestion pipeline for a single data source.

    Returns {"added": N, "updated": N, "skipped": N}.
    """
    # 1. Pull raw chunks
    raw_chunks = source.pull()
    logger.info("Pulled %d raw chunks", len(raw_chunks))

    # 2. Enforce token limit
    chunks = enforce_chunk_limit(raw_chunks, max_tokens=max_chunk_tokens)
    logger.info("After chunk splitting: %d chunks", len(chunks))

    if not chunks:
        return {"added": 0, "updated": 0, "skipped": 0}

    # 3. Compute content hashes
    for chunk in chunks:
        chunk.metadata["content_hash"] = _content_hash(chunk.content)
        chunk.metadata["embedding_dim"] = embedding_provider.embedding_dim

    # 4. Check existing hashes to determine what needs embedding
    source_name = chunks[0].source
    existing_hashes = db.get_chunk_hashes(source_name)
    chunks_to_embed: list[Chunk] = []
    skipped = 0

    for chunk in chunks:
        existing_hash = existing_hashes.get(chunk.source_id, "")
        if existing_hash == chunk.metadata["content_hash"]:
            skipped += 1
        else:
            chunks_to_embed.append(chunk)

    logger.info(
        "Need to embed: %d, skipping: %d", len(chunks_to_embed), skipped
    )

    if not chunks_to_embed:
        return {"added": 0, "updated": 0, "skipped": skipped}

    # 5. Embed in batches
    all_embeddings: list[list[float]] = []
    for i in range(0, len(chunks_to_embed), batch_size):
        batch = chunks_to_embed[i : i + batch_size]
        texts = [c.content for c in batch]
        embeddings = embedding_provider.embed_batch(texts)
        all_embeddings.extend(embeddings)
        logger.info(
            "Embedded batch %d-%d / %d",
            i,
            min(i + batch_size, len(chunks_to_embed)),
            len(chunks_to_embed),
        )

    # 6. Build upsert records
    now = datetime.now(timezone.utc).isoformat()
    records = []
    for chunk, emb in zip(chunks_to_embed, all_embeddings):
        records.append(
            {
                "content": chunk.content,
                "embedding": emb,
                "source": chunk.source,
                "source_id": chunk.source_id,
                "visibility": chunk.visibility,
                "metadata": chunk.metadata,
                "updated_at": now,
            }
        )

    # 7. Upsert
    result = db.upsert_chunks(records)
    result["skipped"] = result.get("skipped", 0) + skipped
    return result
