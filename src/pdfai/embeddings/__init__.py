"""Embedding provider implementations.

Note: Anthropic does not currently offer a public embeddings API, so
there is no ``AnthropicEmbeddings`` class here. Use :class:`LocalEmbeddings`
(no API key needed), :class:`OpenAIEmbeddings`, or :class:`GeminiEmbeddings`
for the embedding step, and pair any of them with
:class:`pdfai.llm.AnthropicLLM` for the answer-generation step.
"""

from .base import EmbeddingProvider
from .local import LocalEmbeddings
from .openai_embeddings import OpenAIEmbeddings
from .gemini_embeddings import GeminiEmbeddings

__all__ = [
    "EmbeddingProvider",
    "LocalEmbeddings",
    "OpenAIEmbeddings",
    "GeminiEmbeddings",
]
