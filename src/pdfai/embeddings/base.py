"""Base interface for embedding providers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List, Sequence


class EmbeddingProvider(ABC):
    """Common interface every embedding backend must implement."""

    @abstractmethod
    def embed(self, texts: Sequence[str]) -> List[List[float]]:
        """Embed a batch of text strings.

        Args:
            texts: The texts to embed.

        Returns:
            A list of embedding vectors, one per input text, in the
            same order.
        """
        raise NotImplementedError

    def embed_one(self, text: str) -> List[float]:
        """Convenience wrapper to embed a single string."""
        return self.embed([text])[0]
