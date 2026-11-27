"""LLM provider backed by the OpenAI chat completions API."""

from __future__ import annotations

import os
from typing import Optional

from .base import LLMProvider

_DEFAULT_MODEL = "gpt-4o-mini"


class OpenAILLM(LLMProvider):
    """Answer generation via OpenAI chat models.

    Requires the optional ``openai`` extra:
    ``pip install open-pdf-ai-assistant[openai]``

    Reads the API key from the ``OPENAI_API_KEY`` environment variable
    by default; never hardcode API keys in source code.
    """

    def __init__(self, model: str = _DEFAULT_MODEL, api_key: Optional[str] = None, temperature: float = 0.2) -> None:
        try:
            from openai import OpenAI
        except ImportError as exc:  # pragma: no cover - exercised via integration only
            raise ImportError(
                "OpenAILLM requires the openai package. "
                "Install it with: pip install open-pdf-ai-assistant[openai]"
            ) from exc

        key = api_key or os.environ.get("OPENAI_API_KEY")
        if not key:
            raise ValueError(
                "No OpenAI API key found. Set the OPENAI_API_KEY environment "
                "variable or pass api_key explicitly."
            )

        self._client = OpenAI(api_key=key)
        self._model = model
        self._temperature = temperature

    def generate(self, prompt: str, system: Optional[str] = None) -> str:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        response = self._client.chat.completions.create(
            model=self._model,
            messages=messages,
            temperature=self._temperature,
        )
        return response.choices[0].message.content or ""
