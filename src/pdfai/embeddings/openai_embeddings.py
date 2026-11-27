"""Embedding provider backed by the OpenAI embeddings API."""

from __future__ import annotations

import os
from typing import List, Optional, Sequence

from .base import EmbeddingProvider

_DEFAULT_MODEL = "text-embedding-3-small"


class OpenAIEmbeddings(EmbeddingProvider):
    """Embeddings computed via the OpenAI API.

    Requires the optional ``openai`` extra:
    ``pip install open-pdf-ai-assistant[openai]``

    Reads the API key from the ``OPENAI_API_KEY`` environment variable
    by default; never hardcode API keys in source code.
    """

    def __init__(self, model: str = _DEFAULT_MODEL, api_key: Optional[str] = None) -> None:
        try:
            from openai import OpenAI
        except ImportError as exc:  # pragma: no cover - exercised via integration only
            raise ImportError(
                "OpenAIEmbeddings requires the openai package. "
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

    def embed(self, texts: Sequence[str]) -> List[List[float]]:
        response = self._client.embeddings.create(model=self._model, input=list(texts))
        return [item.embedding for item in response.data]
