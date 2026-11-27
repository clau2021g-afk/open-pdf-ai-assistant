"""Embedding provider backed by Google's Gemini embeddings API
(via the google-genai SDK)."""

from __future__ import annotations

import os
from typing import List, Optional, Sequence

from .base import EmbeddingProvider

_DEFAULT_MODEL = "text-embedding-004"


class GeminiEmbeddings(EmbeddingProvider):
    """Embeddings computed via the Google Gemini API.

    Requires the optional ``gemini`` extra:
    ``pip install open-pdf-ai-assistant[gemini]``

    Reads the API key from the ``GOOGLE_API_KEY`` environment variable
    by default; never hardcode API keys in source code.

    Uses the current ``google-genai`` SDK (the older
    ``google-generativeai`` package has been deprecated by Google).
    """

    def __init__(self, model: str = _DEFAULT_MODEL, api_key: Optional[str] = None) -> None:
        try:
            from google import genai
        except ImportError as exc:  # pragma: no cover - exercised via integration only
            raise ImportError(
                "GeminiEmbeddings requires the google-genai package. "
                "Install it with: pip install open-pdf-ai-assistant[gemini]"
            ) from exc

        key = api_key or os.environ.get("GOOGLE_API_KEY")
        if not key:
            raise ValueError(
                "No Google API key found. Set the GOOGLE_API_KEY environment "
                "variable or pass api_key explicitly."
            )

        self._client = genai.Client(api_key=key)
        self._model = model

    def embed(self, texts: Sequence[str]) -> List[List[float]]:
        result = self._client.models.embed_content(model=self._model, contents=list(texts))
        return [embedding.values for embedding in result.embeddings]
