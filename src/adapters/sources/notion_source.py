"""Notion data source adapter."""

from __future__ import annotations

import logging
from typing import Any, Literal

from notion_client import Client as NotionClient

from adapters.sources import Chunk, DataSource

logger = logging.getLogger(__name__)


# -----------------------------------------------------------------------
# Block-to-Markdown converter
# -----------------------------------------------------------------------

def _rich_text_to_md(rich_texts: list[dict]) -> str:
    """Convert Notion rich_text array to markdown string."""
    parts: list[str] = []
    for rt in rich_texts:
        text = rt.get("plain_text", "")
        annotations = rt.get("annotations", {})
        if annotations.get("bold"):
            text = f"**{text}**"
        if annotations.get("italic"):
            text = f"*{text}*"
        if annotations.get("code"):
            text = f"`{text}`"
        if annotations.get("strikethrough"):
            text = f"~~{text}~~"
        parts.append(text)
    return "".join(parts)


def _block_to_md(block: dict, depth: int = 0) -> str:
    """Convert a single Notion block to a markdown line."""
    btype = block.get("type", "")
    data = block.get(btype, {})
    indent = "  " * depth

    if btype == "paragraph":
        return indent + _rich_text_to_md(data.get("rich_text", []))

    if btype in ("heading_1", "heading_2", "heading_3"):
        level = int(btype[-1])
        prefix = "#" * level
        return f"{prefix} {_rich_text_to_md(data.get('rich_text', []))}"

    if btype == "bulleted_list_item":
        return f"{indent}- {_rich_text_to_md(data.get('rich_text', []))}"

    if btype == "numbered_list_item":
        return f"{indent}1. {_rich_text_to_md(data.get('rich_text', []))}"

    if btype == "code":
        lang = data.get("language", "")
        code_text = _rich_text_to_md(data.get("rich_text", []))
        return f"{indent}```{lang}\n{indent}{code_text}\n{indent}```"

    if btype == "quote":
        text = _rich_text_to_md(data.get("rich_text", []))
        return f"{indent}> {text}"

    if btype == "callout":
        icon = data.get("icon", {}).get("emoji", "💡")
        text = _rich_text_to_md(data.get("rich_text", []))
        return f"{indent}> {icon} {text}"

    if btype == "toggle":
        return f"{indent}<details>\n{indent}<summary>{_rich_text_to_md(data.get('rich_text', []))}</summary>"

    if btype == "divider":
        return f"{indent}---"

    return ""


def _blocks_to_markdown(
    notion: NotionClient,
    block_id: str,
    depth: int = 0,
) -> list[str]:
    """Recursively fetch child blocks and convert to markdown lines."""
    lines: list[str] = []
    cursor = None

    while True:
        response = notion.blocks.children.list(
            block_id=block_id,
            start_cursor=cursor,
            page_size=100,
        )

        for block in response["results"]:
            md_line = _block_to_md(block, depth)
            if md_line:
                lines.append(md_line)

            # Recurse into children
            if block.get("has_children"):
                child_lines = _blocks_to_markdown(
                    notion, block["id"], depth + 1
                )
                lines.extend(child_lines)

                # Close toggle if needed
                if block.get("type") == "toggle":
                    lines.append("  " * depth + "</details>")

        if not response.get("has_more"):
            break
        cursor = response.get("next_cursor")

    return lines


# -----------------------------------------------------------------------
# Source adapter
# -----------------------------------------------------------------------

class NotionSource(DataSource):
    """Pull pages from a Notion workspace."""

    def __init__(
        self,
        api_key: str,
        root_page_id: str | None = None,
        default_visibility: Literal["public", "private"] = "private",
    ) -> None:
        self._notion = NotionClient(auth=api_key)
        self._root_page_id = root_page_id
        self._default_visibility = default_visibility

    def pull(self) -> list[Chunk]:
        chunks: list[Chunk] = []

        pages = self._get_pages()
        logger.info("Found %d Notion pages", len(pages))

        for page in pages:
            page_id = page["id"]
            title = self._get_page_title(page)
            last_edited = page.get("last_edited_time", "")

            # Read visibility from page property
            visibility = self._get_visibility(page)

            # Build source_url
            clean_id = page_id.replace("-", "")
            source_url = f"https://notion.so/{clean_id}"

            # Convert blocks to markdown
            md_lines = _blocks_to_markdown(self._notion, page_id)
            content = f"# {title}\n\n" + "\n".join(md_lines) if md_lines else f"# {title}"

            if not content.strip():
                continue

            chunks.append(
                Chunk(
                    content=content,
                    source="notion",
                    source_id=page_id,
                    visibility=visibility,
                    metadata={
                        "title": title,
                        "source_url": source_url,
                        "last_edited_time": last_edited,
                    },
                )
            )

        return chunks

    def _get_pages(self) -> list[dict]:
        """Get all pages — either under root or via search."""
        if self._root_page_id:
            return self._get_child_pages(self._root_page_id)

        # Search all pages the integration has access to
        pages: list[dict] = []
        cursor = None
        while True:
            response = self._notion.search(
                filter={"value": "page", "property": "object"},
                start_cursor=cursor,
                page_size=100,
            )
            pages.extend(response["results"])
            if not response.get("has_more"):
                break
            cursor = response.get("next_cursor")
        return pages

    def _get_child_pages(self, page_id: str) -> list[dict]:
        """Recursively find all child pages under a root page."""
        pages: list[dict] = []
        cursor = None

        while True:
            response = self._notion.blocks.children.list(
                block_id=page_id,
                start_cursor=cursor,
                page_size=100,
            )
            for block in response["results"]:
                if block["type"] == "child_page":
                    try:
                        page = self._notion.pages.retrieve(block["id"])
                        pages.append(page)
                        # Recurse
                        pages.extend(self._get_child_pages(block["id"]))
                    except Exception:
                        logger.warning("Could not retrieve child page %s", block["id"])
                elif block["type"] == "child_database":
                    # Query database for pages
                    pages.extend(self._get_database_pages(block["id"]))

            if not response.get("has_more"):
                break
            cursor = response.get("next_cursor")

        return pages

    def _get_database_pages(self, db_id: str) -> list[dict]:
        """Query all pages inside a Notion database."""
        pages: list[dict] = []
        cursor = None
        while True:
            response = self._notion.databases.query(
                database_id=db_id,
                start_cursor=cursor,
                page_size=100,
            )
            pages.extend(response["results"])
            if not response.get("has_more"):
                break
            cursor = response.get("next_cursor")
        return pages

    @staticmethod
    def _get_page_title(page: dict) -> str:
        """Extract the title from a Notion page object."""
        props = page.get("properties", {})
        for prop in props.values():
            if prop.get("type") == "title":
                title_parts = prop.get("title", [])
                return "".join(t.get("plain_text", "") for t in title_parts)
        return "Untitled"

    def _get_visibility(self, page: dict) -> Literal["public", "private"]:
        """Read visibility from a text property named 'visibility'."""
        props = page.get("properties", {})
        vis_prop = props.get("visibility") or props.get("Visibility")
        if vis_prop:
            ptype = vis_prop.get("type", "")
            if ptype == "rich_text":
                texts = vis_prop.get("rich_text", [])
                val = "".join(t.get("plain_text", "") for t in texts).strip().lower()
                if val in ("public", "private"):
                    return val
            elif ptype == "select":
                sel = vis_prop.get("select")
                if sel:
                    val = sel.get("name", "").strip().lower()
                    if val in ("public", "private"):
                        return val
        return self._default_visibility
