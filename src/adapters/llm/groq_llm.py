"""Groq LLM adapter."""

from __future__ import annotations

from groq import Groq

from src.adapters.llm import LLMProvider


class GroqLLMProvider(LLMProvider):
    """LLM completions via the Groq API."""

    def __init__(
        self,
        api_key: str,
        model: str = "llama-3.3-70b-versatile",
    ) -> None:
        self._client = Groq(api_key=api_key)
        self._model = model

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        response = self._client.chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        return response.choices[0].message.content or ""
