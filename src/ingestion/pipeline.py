"""Ingestion pipeline — pull → chunk → embed → upsert → delete stale."""

from __future__ import annotations

import hashlib
import logging
from datetime import datetime, timezone

from adapters.db import VectorDB
from adapters.embeddings import EmbeddingProvider
from adapters.sources import Chunk, DataSource
from ingestion.chunker import chunk as chunk_text, enforce_chunk_limit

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

    Returns {"added": N, "updated": N, "skipped": N, "deleted": N}.
    """
    # 1. Pull raw content from source
    raw_chunks = source.pull()
    logger.info("Pulled %d raw items from source", len(raw_chunks))

    # 2. Two-phase chunking: structural + semantic
    chunks: list[Chunk] = []
    for raw in raw_chunks:
        sub_chunks = chunk_text(
            text=raw.content,
            source=raw.source,
            source_id=raw.source_id,
            visibility=raw.visibility,
            metadata=raw.metadata,
            max_tokens=max_chunk_tokens,
        )
        chunks.extend(sub_chunks)
    logger.info("After chunking: %d chunks", len(chunks))

    # 3. Safety-net hard limit (should rarely trigger)
    chunks = enforce_chunk_limit(chunks, max_tokens=max_chunk_tokens)

    if not chunks:
        return {"added": 0, "updated": 0, "skipped": 0, "deleted": 0}

    # 4. Compute content hashes
    for c in chunks:
        c.metadata["content_hash"] = _content_hash(c.content)
        c.metadata["embedding_dim"] = embedding_provider.embedding_dim

    # 5. Check existing hashes to determine what needs embedding
    source_name = chunks[0].source
    existing_hashes = db.get_chunk_hashes(source_name)
    chunks_to_embed: list[Chunk] = []
    skipped = 0

    for c in chunks:
        existing_hash = existing_hashes.get(c.source_id, "")
        if existing_hash == c.metadata["content_hash"]:
            skipped += 1
        else:
            chunks_to_embed.append(c)

    logger.info(
        "Need to embed: %d, skipping: %d", len(chunks_to_embed), skipped
    )

    # 6. Embed in batches
    all_embeddings: list[list[float]] = []
    if chunks_to_embed:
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

    # 7. Build upsert records
    now = datetime.now(timezone.utc).isoformat()
    records = []
    for c, emb in zip(chunks_to_embed, all_embeddings):
        records.append(
            {
                "content": c.content,
                "embedding": emb,
                "source": c.source,
                "source_id": c.source_id,
                "visibility": c.visibility,
                "metadata": c.metadata,
                "updated_at": now,
            }
        )

    # 8. Upsert
    if records:
        result = db.upsert_chunks(records)
    else:
        result = {"added": 0, "updated": 0, "skipped": 0}
    result["skipped"] = result.get("skipped", 0) + skipped

    # 9. Delete stale chunks
    incoming_source_ids = {c.source_id for c in chunks}
    stored_ids = db.get_chunk_ids_for_source(source_name)
    deleted = 0

    for stored_sid, stored_chunk_ids in stored_ids.items():
        if stored_sid not in incoming_source_ids:
            count = db.delete_by_source_id(source_name, stored_sid)
            deleted += count

    result["deleted"] = deleted
    if deleted:
        logger.info("Deleted %d stale chunks", deleted)

    return result
