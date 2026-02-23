"""Local files data source adapter."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import frontmatter
from markdown_it import MarkdownIt

from src.adapters.sources import Chunk, DataSource


class LocalFilesSource(DataSource):
    """Ingest .md and .txt files from a local directory."""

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

                if ext == ".md":
                    chunks.extend(self._process_markdown(fpath))
                elif ext == ".txt":
                    chunks.extend(self._process_text(fpath))

        return chunks

    def _process_markdown(self, path: Path) -> list[Chunk]:
        raw = path.read_text(encoding="utf-8", errors="replace")
        post = frontmatter.loads(raw)

        visibility = post.metadata.get("visibility", self._default_visibility)
        content = post.content
        rel_path = str(path.relative_to(self._directory))

        sections = self._split_by_headings(content)
        result: list[Chunk] = []
        for idx, section in enumerate(sections):
            if not section.strip():
                continue
            result.append(
                Chunk(
                    content=section,
                    source="local",
                    source_id=f"{rel_path}::section::{idx}",
                    visibility=visibility,
                    metadata={"file": rel_path, "type": "md_section"},
                )
            )
        return result

    def _process_text(self, path: Path) -> list[Chunk]:
        """Chunk .txt files by token windows (handled by ingestion layer)."""
        raw = path.read_text(encoding="utf-8", errors="replace")
        rel_path = str(path.relative_to(self._directory))

        if not raw.strip():
            return []

        # Return the whole file as a single chunk — the ingestion layer
        # will split it further if it exceeds MAX_CHUNK_TOKENS.
        return [
            Chunk(
                content=raw,
                source="local",
                source_id=f"{rel_path}::full",
                visibility=self._default_visibility,
                metadata={"file": rel_path, "type": "txt"},
            )
        ]

    @staticmethod
    def _split_by_headings(md_text: str) -> list[str]:
        """Split markdown text into sections by headings."""
        md = MarkdownIt()
        tokens = md.parse(md_text)

        lines = md_text.split("\n")
        cut_points: list[int] = []

        for token in tokens:
            if token.type == "heading_open" and token.map is not None:
                cut_points.append(token.map[0])

        if not cut_points:
            return [md_text]

        if cut_points[0] != 0:
            cut_points.insert(0, 0)

        sections: list[str] = []
        for i, start in enumerate(cut_points):
            end = cut_points[i + 1] if i + 1 < len(cut_points) else len(lines)
            section = "\n".join(lines[start:end]).strip()
            if section:
                sections.append(section)

        return sections
