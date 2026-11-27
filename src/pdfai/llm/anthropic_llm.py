"""LLM provider backed by the Anthropic Messages API (Claude)."""

from __future__ import annotations

import os
from typing import Optional

from .base import LLMProvider

_DEFAULT_MODEL = "claude-sonnet-5"
_DEFAULT_MAX_TOKENS = 1024


class AnthropicLLM(LLMProvider):
    """Answer generation via Anthropic's Claude models.

    Requires the optional ``anthropic`` extra:
    ``pip install open-pdf-ai-assistant[anthropic]``

    Reads the API key from the ``ANTHROPIC_API_KEY`` environment
    variable by default; never hardcode API keys in source code.

    Note: Anthropic does not currently provide a public embeddings
    API, so this provider is for the answer-generation step only. Pair
    it with :class:`pdfai.embeddings.LocalEmbeddings`,
    :class:`pdfai.embeddings.OpenAIEmbeddings`, or
    :class:`pdfai.embeddings.GeminiEmbeddings` for the embedding step.
    """

    def __init__(
        self,
        model: str = _DEFAULT_MODEL,
        api_key: Optional[str] = None,
        max_tokens: int = _DEFAULT_MAX_TOKENS,
    ) -> None:
        try:
            from anthropic import Anthropic
        except ImportError as exc:  # pragma: no cover - exercised via integration only
            raise ImportError(
                "AnthropicLLM requires the anthropic package. "
                "Install it with: pip install open-pdf-ai-assistant[anthropic]"
            ) from exc

        key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            raise ValueError(
                "No Anthropic API key found. Set the ANTHROPIC_API_KEY "
                "environment variable or pass api_key explicitly."
            )

        self._client = Anthropic(api_key=key)
        self._model = model
        self._max_tokens = max_tokens

    def generate(self, prompt: str, system: Optional[str] = None) -> str:
        kwargs = {
            "model": self._model,
            "max_tokens": self._max_tokens,
            "messages": [{"role": "user", "content": prompt}],
        }
        if system:
            kwargs["system"] = system

        response = self._client.messages.create(**kwargs)
        return "".join(block.text for block in response.content if block.type == "text")
