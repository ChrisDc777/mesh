"""GitHub data source adapter."""

from __future__ import annotations

from github import Github

from adapters.sources import Chunk, DataSource


class GitHubSource(DataSource):
    """Pull repos + READMEs from a GitHub account.

    Returns raw content — the ingestion layer handles all chunking.
    """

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
            source_url = f"https://github.com/{self._username}/{repo.name}"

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
                    metadata={
                        "type": "repo_meta",
                        "source_url": source_url,
                    },
                )
            )

            # README — return whole content, chunker handles splitting
            try:
                readme = repo.get_readme()
                content = readme.decoded_content.decode("utf-8", errors="replace")
                if content.strip():
                    chunks.append(
                        Chunk(
                            content=content,
                            source="github",
                            source_id=f"{repo.name}::readme",
                            visibility=visibility,
                            metadata={
                                "type": "readme",
                                "source_url": source_url,
                            },
                        )
                    )
            except Exception:
                pass

        return chunks
