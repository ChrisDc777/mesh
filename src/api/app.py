"""FastAPI application with lifespan context."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.config import get_embedding_provider, get_settings, get_vector_db, get_llm_provider

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup: validate embedding dim against stored DB value."""
    settings = get_settings()

    # Instantiate adapters
    db = get_vector_db(settings)
    db.initialize()

    embedding_provider = get_embedding_provider(settings)
    llm_provider = get_llm_provider(settings)

    current_dim = embedding_provider.embedding_dim
    stored_dim = db.get_stored_embedding_dim()

    if stored_dim is not None:
        if stored_dim != current_dim:
            raise RuntimeError(
                f"Embedding dimension mismatch! "
                f"DB has dim={stored_dim} but the configured provider "
                f"({settings.EMBEDDING_PROVIDER}) produces dim={current_dim}. "
                f"If you switched providers, wipe the DB file first."
            )
        logger.info("Embedding dim validated: %d (matches DB)", current_dim)
    else:
        db.set_embedding_dim(current_dim)
        logger.info("Wrote embedding dim to DB: %d", current_dim)

    # Store on app.state for route access
    app.state.settings = settings
    app.state.db = db
    app.state.embedding_provider = embedding_provider
    app.state.llm_provider = llm_provider

    yield  # app runs

    # Shutdown — nothing to clean up for now


app = FastAPI(title="Mesh — Personal Knowledge RAG", lifespan=lifespan)

# CORS — allow all origins for now
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register routes (import after app creation to avoid circular import)
from src.api.routes import router  # noqa: E402

app.include_router(router)
