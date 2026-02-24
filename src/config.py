"""Central configuration — all env vars are read here and nowhere else."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=os.path.join(ROOT_DIR, ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # API keys
    GEMINI_API_KEY: str = ""
    GROQ_API_KEY: str = ""
    GITHUB_TOKEN: str = ""

    # Auth
    PRIVATE_TOKEN: str = ""

    # Provider selection
    EMBEDDING_PROVIDER: Literal["gemini", "ollama"] = "gemini"
    LLM_PROVIDER: Literal["groq", "ollama"] = "groq"

    # Ollama
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    OLLAMA_EMBED_MODEL: str = "nomic-embed-text"
    OLLAMA_LLM_MODEL: str = "llama3.2"

    # Data sources
    GITHUB_USERNAME: str = ""
    GITHUB_PRIVATE_REPOS: str = ""
    LOCAL_FILES_DIR: str = "./data"

    # Database
    DB_PATH: str = "./mesh.db"

    # Defaults
    DEFAULT_VISIBILITY: Literal["public", "private"] = "private"
    MAX_CHUNK_TOKENS: int = 512
    MAX_CONTEXT_TOKENS: int = 3000


def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()


# ---------------------------------------------------------------------------
# Adapter factories — concrete imports live ONLY here
# ---------------------------------------------------------------------------

def get_vector_db(settings: Settings | None = None):
    """Instantiate the configured VectorDB adapter."""
    from adapters.db.sqlite_vec import SQLiteVecDB

    s = settings or get_settings()
    return SQLiteVecDB(db_path=s.DB_PATH)


def get_embedding_provider(settings: Settings | None = None):
    """Instantiate the configured EmbeddingProvider."""
    s = settings or get_settings()

    if s.EMBEDDING_PROVIDER == "ollama":
        from adapters.embeddings.ollama_embed import OllamaEmbeddingProvider

        return OllamaEmbeddingProvider(
            base_url=s.OLLAMA_BASE_URL,
            model=s.OLLAMA_EMBED_MODEL,
        )

    from adapters.embeddings.gemini import GeminiEmbeddingProvider

    return GeminiEmbeddingProvider(api_key=s.GEMINI_API_KEY)


def get_llm_provider(settings: Settings | None = None):
    """Instantiate the configured LLMProvider."""
    s = settings or get_settings()

    if s.LLM_PROVIDER == "ollama":
        from adapters.llm.ollama_llm import OllamaLLMProvider

        return OllamaLLMProvider(
            base_url=s.OLLAMA_BASE_URL,
            model=s.OLLAMA_LLM_MODEL,
        )

    from adapters.llm.groq_llm import GroqLLMProvider

    return GroqLLMProvider(api_key=s.GROQ_API_KEY)


def get_data_sources(settings: Settings | None = None):
    """Return a dict of source_name → DataSource instances."""
    s = settings or get_settings()
    sources: dict = {}

    if s.GITHUB_TOKEN:
        from adapters.sources.github_source import GitHubSource

        sources["github"] = GitHubSource(
            token=s.GITHUB_TOKEN,
            username=s.GITHUB_USERNAME,
            private_repos=s.GITHUB_PRIVATE_REPOS,
        )

    from adapters.sources.local_files import LocalFilesSource

    sources["local"] = LocalFilesSource(
        directory=s.LOCAL_FILES_DIR,
        default_visibility=s.DEFAULT_VISIBILITY,
    )

    return sources
