"""Local files data source adapter."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import frontmatter

from adapters.sources import Chunk, DataSource


class LocalFilesSource(DataSource):
    """Ingest .md and .txt files from a local directory.

    Returns raw file content — the ingestion layer handles all chunking.
    """

    def __init__(
        self,
        directory: str,
        default_visibility: Literal["public", "private"] = "private",
    ) -> None:
        self._directory = Path(directory)
        self._default_visibility = default_visibility

    def pull(self) -> list[Chunk]:
        chunks: list[Chunk] = []
        if not self._directory.exists():
            return chunks

        for root, _dirs, files in os.walk(self._directory):
            for fname in files:
                fpath = Path(root) / fname
                ext = fpath.suffix.lower()

                if ext in (".md", ".txt"):
                    chunks.extend(self._process_file(fpath, ext))

        return chunks

    def _process_file(self, path: Path, ext: str) -> list[Chunk]:
        raw = path.read_text(encoding="utf-8", errors="replace")
        rel_path = str(path.relative_to(self._directory))

        if not raw.strip():
            return []

        visibility = self._default_visibility

        # Parse frontmatter for .md files
        if ext == ".md":
            post = frontmatter.loads(raw)
            visibility = post.metadata.get("visibility", self._default_visibility)
            raw = post.content

        return [
            Chunk(
                content=raw,
                source="local",
                source_id=rel_path,
                visibility=visibility,
                metadata={
                    "file": rel_path,
                    "type": "md" if ext == ".md" else "txt",
                },
            )
        ]
