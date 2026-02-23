"""Ollama LLM adapter."""

from __future__ import annotations

import ollama as ollama_sdk

from src.adapters.llm import LLMProvider


class OllamaLLMProvider(LLMProvider):
    """LLM completions via a local Ollama instance."""

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: str = "llama3.2",
    ) -> None:
        self._client = ollama_sdk.Client(host=base_url)
        self._model = model

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        response = self._client.chat(
            model=self._model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        return response["message"]["content"]
