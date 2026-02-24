# Mesh

A Personal Knowledge RAG (Retrieval-Augmented Generation) system that lets you sync notes, GitHub repositories, and local files, then query them using natural language.

![MIT License](https://img.shields.io/badge/license-MIT-blue.svg)
![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)

## Overview

Mesh ingests content from multiple sources (GitHub repositories, local markdown files), chunks and embeds them, and stores them in a local vector database. You can then query your knowledge base using an LLM with context retrieved from your synced data.

```
Data Sources → Ingestion → Embeddings → Vector DB (SQLite+vec)
                                               ↓
User Query → Embedding → Similarity Search → LLM → Answer
```

## Features

- **Multiple data sources**: GitHub repositories (public/private) and local files
- **Flexible embedding providers**: Google Gemini or local Ollama
- **Flexible LLM providers**: Groq API or local Ollama
- **Privacy controls**: Mark content as public or private with token-based access
- **Local-first**: Uses SQLite with sqlite-vec extension for vector search
- **CLI tool**: Simple command-line interface for syncing data

## Architecture

### Adapters (`src/adapters/`)

| Module | Purpose |
|--------|---------|
| `db/` | Vector database implementations (SQLite-vec) |
| `embeddings/` | Embedding providers (Gemini, Ollama) |
| `llm/` | LLM providers (Groq, Ollama) |
| `sources/` | Data source adapters (GitHub, Local Files) |

### Core Modules

| Module | Purpose |
|--------|---------|
| `config.py` | Central configuration via Pydantic Settings |
| `ingestion/pipeline.py` | Orchestrates pull → chunk → embed → upsert |
| `ingestion/chunker.py` | Splits content into token-limited chunks |
| `query/handler.py` | RAG query pipeline (embed → search → LLM) |
| `api/` | FastAPI REST endpoints |

## Installation

1. Clone the repository:
```bash
git clone https://github.com/yourusername/mesh.git
cd mesh
```

2. Create and activate a virtual environment:
```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -e .
```

4. Set up environment variables:
```bash
cp .env.example .env
# Edit .env with your API keys and settings
```

## Configuration

Edit `.env` with your preferences:

```env
# API Keys
GEMINI_API_KEY=your-gemini-api-key
GROQ_API_KEY=your-groq-api-key
GITHUB_TOKEN=your-github-personal-access-token

# Auth
PRIVATE_TOKEN=your-secret-bearer-token

# Provider Selection (gemini | ollama)
EMBEDDING_PROVIDER=gemini
LLM_PROVIDER=groq

# Ollama (for local dev)
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_EMBED_MODEL=nomic-embed-text
OLLAMA_LLM_MODEL=llama3.2

# Data Sources
GITHUB_USERNAME=your-github-username
GITHUB_PRIVATE_REPOS=
LOCAL_FILES_DIR=./data

# Database
DB_PATH=./mesh.db

# Defaults
DEFAULT_VISIBILITY=private
MAX_CHUNK_TOKENS=512
MAX_CONTEXT_TOKENS=3000
```

### Data Source Setup

**GitHub**: Create a personal access token with `repo` scope to read repositories and pull READMEs.

**Local Files**: Place `.md` or `.txt` files in the directory specified by `LOCAL_FILES_DIR`.

## Usage

### Sync (Ingest Data)

Run the CLI to ingest data from configured sources:

```bash
# Sync all sources
sync --source all

# Sync only GitHub
sync --source github

# Sync only local files
sync --source local
```

### API Server

Start the FastAPI server:

```bash
uvicorn api.app:app --reload
```

The API will be available at `http://localhost:8000`.

#### API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Health check with provider info |
| `/query` | POST | RAG query endpoint |

#### Query Request

```json
{
  "q": "your question here",
  "visibility": "public"
}
```

**Headers:**
- `Authorization: Bearer <token>` - Required to access private content

**Response:**
```json
{
  "answer": "The answer to your question...",
  "sources": [
    {
      "source": "github",
      "source_id": "repo:README.md",
      "visibility": "public",
      "updated_at": "2024-01-01T00:00:00Z"
    }
  ],
  "effective_visibility": "public",
  "chunks_used": 3,
  "chunks_found": 10
}
```

### Using with Local Ollama

For privacy-focused local processing, run Ollama and configure:

```env
EMBEDDING_PROVIDER=ollama
LLM_PROVIDER=ollama
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_EMBED_MODEL=nomic-embed-text
OLLAMA_LLM_MODEL=llama3.2
```

## Data Model

### Chunk

| Field | Type | Description |
|-------|------|-------------|
| `content` | str | Text content |
| `source` | str | "github" or "local" |
| `source_id` | str | Unique identifier (e.g., `repo:README.md`) |
| `visibility` | "public" \| "private" | Access level |
| `metadata` | dict | Additional metadata |

### Query Result

| Field | Type | Description |
|-------|------|-------------|
| `answer` | str | LLM-generated answer |
| `sources` | list[SourceRef] | Source references used |
| `effective_visibility` | "public" \| "all" | Actual visibility level |
| `chunks_used` | int | Number of chunks in context |
| `chunks_found` | int | Total candidate chunks |

## License

MIT
