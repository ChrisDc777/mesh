"""CLI entrypoint for ingestion."""

from __future__ import annotations

import logging
import sys

import typer

from config import (
    get_data_sources,
    get_embedding_provider,
    get_settings,
    get_vector_db,
)
from ingestion.pipeline import ingest

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

app = typer.Typer(help="Mesh ingestion CLI")


@app.command()
def sync(
    source: str = typer.Option(
        "all",
        help="Which source to ingest: github, local, notion, linkedin, or all",
    ),
) -> None:
    """Ingest data from configured sources into the vector DB."""
    settings = get_settings()

    # Initialise shared resources
    db = get_vector_db(settings)
    db.initialize()

    embedding_provider = get_embedding_provider(settings)

    # Validate / write embedding dim
    current_dim = embedding_provider.embedding_dim
    stored_dim = db.get_stored_embedding_dim()

    if stored_dim is not None:
        if stored_dim != current_dim:
            logger.error(
                "Embedding dimension mismatch! DB has dim=%d but "
                "the configured provider (%s) produces dim=%d. "
                "Wipe the DB file if you switched providers.",
                stored_dim,
                settings.EMBEDDING_PROVIDER,
                current_dim,
            )
            raise typer.Exit(code=1)
    else:
        db.set_embedding_dim(current_dim)
        logger.info("Stored embedding dim: %d", current_dim)

    all_sources = get_data_sources(settings)

    # Filter to requested source(s)
    if source != "all":
        if source not in all_sources:
            logger.error(
                "Unknown source '%s'. Available: %s",
                source,
                list(all_sources.keys()),
            )
            raise typer.Exit(code=1)
        targets = {source: all_sources[source]}
    else:
        targets = all_sources

    # Run ingestion — each source independent, one failing doesn't abort others
    successes = 0
    failures = 0

    for name, data_source in targets.items():
        logger.info("=== Ingesting source: %s ===", name)
        try:
            # LinkedIn always wipes before re-ingesting
            if name == "linkedin":
                deleted = db.delete_by_source("linkedin")
                if deleted:
                    logger.info("[linkedin] Wiped %d existing chunks for full re-index", deleted)

            result = ingest(
                source=data_source,
                embedding_provider=embedding_provider,
                db=db,
                max_chunk_tokens=settings.MAX_CHUNK_TOKENS,
            )
            logger.info(
                "[%s] added=%d  updated=%d  skipped=%d  deleted=%d",
                name,
                result["added"],
                result["updated"],
                result["skipped"],
                result.get("deleted", 0),
            )
            successes += 1
        except Exception:
            logger.exception("Failed to ingest source '%s'", name)
            failures += 1

    logger.info("=== Ingestion complete (success=%d, failed=%d) ===", successes, failures)

    # Exit non-zero only if ALL sources failed
    if successes == 0 and failures > 0:
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
