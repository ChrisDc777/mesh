"""GitHub data source adapter."""

from __future__ import annotations

from github import Github
from markdown_it import MarkdownIt

from src.adapters.sources import Chunk, DataSource


class GitHubSource(DataSource):
    """Pull repos + READMEs from a GitHub account."""

    def __init__(
        self,
        token: str,
        username: str,
        private_repos: str = "",
    ) -> None:
        self._gh = Github(token)
        self._username = username
        self._private_set = {
            r.strip()
            for r in private_repos.split(",")
            if r.strip()
        }

    def pull(self) -> list[Chunk]:
        chunks: list[Chunk] = []
        user = self._gh.get_user(self._username)

        for repo in user.get_repos():
            if repo.fork:
                continue

            visibility = (
                "private" if repo.name in self._private_set else "public"
            )

            # Repo metadata chunk
            topics = repo.get_topics() if not repo.private else []
            meta_lines = [
                f"# {repo.name}",
                "",
                f"**Description:** {repo.description or 'N/A'}",
                f"**Language:** {repo.language or 'N/A'}",
                f"**Stars:** {repo.stargazers_count}",
                f"**Topics:** {', '.join(topics) if topics else 'N/A'}",
            ]
            chunks.append(
                Chunk(
                    content="\n".join(meta_lines),
                    source="github",
                    source_id=f"{repo.name}::meta",
                    visibility=visibility,
                    metadata={"type": "repo_meta"},
                )
            )

            # README chunks — split by heading sections
            try:
                readme = repo.get_readme()
                content = readme.decoded_content.decode("utf-8", errors="replace")
                sections = self._split_by_headings(content)
                for idx, section in enumerate(sections):
                    if not section.strip():
                        continue
                    chunks.append(
                        Chunk(
                            content=section,
                            source="github",
                            source_id=f"{repo.name}::readme::{idx}",
                            visibility=visibility,
                            metadata={"type": "readme_section"},
                        )
                    )
            except Exception:
                # No README — that's fine
                pass

        return chunks

    @staticmethod
    def _split_by_headings(md_text: str) -> list[str]:
        """Split markdown text into sections by headings using markdown-it-py."""
        md = MarkdownIt()
        tokens = md.parse(md_text)

        sections: list[str] = []
        lines = md_text.split("\n")
        cut_points: list[int] = []

        for token in tokens:
            if token.type == "heading_open" and token.map is not None:
                cut_points.append(token.map[0])

        if not cut_points:
            return [md_text]

        # Add 0 at start if first heading isn't at line 0
        if cut_points[0] != 0:
            cut_points.insert(0, 0)

        for i, start in enumerate(cut_points):
            end = cut_points[i + 1] if i + 1 < len(cut_points) else len(lines)
            section = "\n".join(lines[start:end]).strip()
            if section:
                sections.append(section)

        return sections
