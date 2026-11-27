"""Local, offline embedding provider backed by sentence-transformers.

This is the recommended default for getting started without any API
keys at all: the model is downloaded once from Hugging Face and then
runs entirely on your machine.
"""

from __future__ import annotations

from typing import List, Sequence

from .base import EmbeddingProvider

_DEFAULT_MODEL = "all-MiniLM-L6-v2"


class LocalEmbeddings(EmbeddingProvider):
    """Embeddings computed locally with a sentence-transformers model.

    Requires the optional ``local`` extra:
    ``pip install open-pdf-ai-assistant[local]``
    """

    def __init__(self, model_name: str = _DEFAULT_MODEL) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover - exercised via integration only
            raise ImportError(
                "LocalEmbeddings requires sentence-transformers. "
                "Install it with: pip install open-pdf-ai-assistant[local]"
            ) from exc

        self._model = SentenceTransformer(model_name)

    def embed(self, texts: Sequence[str]) -> List[List[float]]:
        vectors = self._model.encode(list(texts), convert_to_numpy=True)
        return [vector.tolist() for vector in vectors]
