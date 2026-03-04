"""RAG query handler — embed → search → budget → prompt → LLM."""

from __future__ import annotations

import logging
from typing import Any, Literal

import tiktoken

from adapters.db import VectorDB
from adapters.embeddings import EmbeddingProvider
from adapters.llm import LLMProvider
from query.models import QueryResult, SourceRef

logger = logging.getLogger(__name__)

_enc = tiktoken.get_encoding("cl100k_base")

SYSTEM_PROMPT = """\
You are a helpful personal knowledge assistant. Answer the user's question
using ONLY the provided context chunks. If the context does not contain enough
information to answer, say so honestly. Cite the source/source_id of chunks
you use in your answer when relevant.
"""


def _count_tokens(text: str) -> int:
    return len(_enc.encode(text))


def query(
    q: str,
    visibility: Literal["public", "all"],
    embedding_provider: EmbeddingProvider,
    llm_provider: LLMProvider,
    db: VectorDB,
    max_context_tokens: int = 3000,
) -> QueryResult:
    """Execute the full RAG pipeline for a user query."""

    # 1. Embed query (normalised automatically)
    query_embedding = embedding_provider.embed(q)

    # 2. Similarity search
    candidates = db.search(
        embedding=query_embedding,
        top_k=10,
        visibility=visibility,
    )
    chunks_found = len(candidates)
    logger.info("Found %d candidate chunks", chunks_found)

    # 3. Context budget — iterate in score order, skip if doesn't fit
    context_chunks: list[dict[str, Any]] = []
    token_budget = max_context_tokens
    for candidate in candidates:
        chunk_tokens = _count_tokens(candidate["content"])
        if chunk_tokens > token_budget:
            continue  # skip entirely — never truncate mid-chunk
        context_chunks.append(candidate)
        token_budget -= chunk_tokens

    chunks_used = len(context_chunks)
    logger.info("Using %d chunks within token budget", chunks_used)

    # 4. Build RAG prompt
    context_blocks = []
    for i, chunk in enumerate(context_chunks, 1):
        context_blocks.append(
            f"[{i}] source={chunk['source']} "
            f"source_id={chunk['source_id']}\n{chunk['content']}"
        )

    user_prompt = (
        "Context:\n"
        + "\n\n".join(context_blocks)
        + f"\n\nQuestion: {q}"
    )

    # 5. LLM completion
    answer = llm_provider.complete(SYSTEM_PROMPT, user_prompt)

    # 6. Build result
    sources = [
        SourceRef(
            source=c["source"],
            source_id=c["source_id"],
            visibility=c["visibility"],
            updated_at=c["updated_at"],
            section=c.get("metadata", {}).get("section"),
            source_url=c.get("metadata", {}).get("source_url"),
        )
        for c in context_chunks
    ]

    return QueryResult(
        answer=answer,
        sources=sources,
        effective_visibility=visibility,
        chunks_used=chunks_used,
        chunks_found=chunks_found,
    )
