"""LinkedIn PDF data source adapter."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Literal

from adapters.sources import Chunk, DataSource

logger = logging.getLogger(__name__)

# Headings typically found in LinkedIn's exported PDF
_SECTION_PATTERN = re.compile(
    r"^(Summary|Experience|Education|Skills|Certifications|Projects|"
    r"Honors & Awards|Languages|Volunteer Experience|Publications|"
    r"Organizations|Courses)\s*$",
    re.IGNORECASE | re.MULTILINE,
)


class LinkedInSource(DataSource):
    """Ingest a manually exported LinkedIn PDF.

    Always does a full wipe-and-reindex — no incremental syncing.
    Skips gracefully if path is not set or file doesn't exist.
    """

    def __init__(
        self,
        pdf_path: str = "",
        visibility: Literal["public", "private"] = "public",
    ) -> None:
        self._pdf_path = pdf_path
        self._visibility = visibility

    def pull(self) -> list[Chunk]:
        if not self._pdf_path:
            logger.warning("LINKEDIN_PDF_PATH not set — skipping LinkedIn source")
            return []

        path = Path(self._pdf_path)
        if not path.exists():
            logger.warning("LinkedIn PDF not found at %s — skipping", path)
            return []

        try:
            from pypdf import PdfReader
        except ImportError:
            logger.error("pypdf not installed — cannot parse LinkedIn PDF")
            return []

        reader = PdfReader(path)
        full_text = "\n".join(
            page.extract_text() or "" for page in reader.pages
        )

        if not full_text.strip():
            logger.warning("LinkedIn PDF is empty")
            return []

        sections = self._split_sections(full_text)
        chunks: list[Chunk] = []

        for name, body in sections:
            if not body.strip():
                continue
            chunks.append(
                Chunk(
                    content=f"# {name}\n\n{body}",
                    source="linkedin",
                    source_id=name.lower().replace(" ", "_"),
                    visibility=self._visibility,
                    metadata={
                        "file": path.name,
                        "type": "linkedin_section",
                        "section": name,
                    },
                )
            )

        return chunks

    @staticmethod
    def _split_sections(text: str) -> list[tuple[str, str]]:
        """Split LinkedIn PDF text into (section_name, body) tuples."""
        matches = list(_SECTION_PATTERN.finditer(text))

        if not matches:
            return [("Profile", text)]

        sections: list[tuple[str, str]] = []

        # Content before the first heading
        pre = text[: matches[0].start()].strip()
        if pre:
            sections.append(("Profile", pre))

        for i, match in enumerate(matches):
            name = match.group(1).strip()
            start = match.end()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
            body = text[start:end].strip()
            sections.append((name, body))

        return sections
