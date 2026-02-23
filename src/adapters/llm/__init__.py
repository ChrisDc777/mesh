"""LLMProvider abstract base class."""

from __future__ import annotations

from abc import ABC, abstractmethod


class LLMProvider(ABC):
    """Interface every LLM adapter must implement."""

    @abstractmethod
    def complete(self, system_prompt: str, user_prompt: str) -> str:
        """Send system + user prompt and return the assistant's text reply."""
