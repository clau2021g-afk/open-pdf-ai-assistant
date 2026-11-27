"""Base interface for LLM (chat/generation) providers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional


class LLMProvider(ABC):
    """Common interface every LLM backend must implement."""

    @abstractmethod
    def generate(self, prompt: str, system: Optional[str] = None) -> str:
        """Generate a text completion for the given prompt.

        Args:
            prompt: The user-facing prompt (typically the question plus
                retrieved context).
            system: An optional system/instruction message.

        Returns:
            The model's text response.
        """
        raise NotImplementedError
