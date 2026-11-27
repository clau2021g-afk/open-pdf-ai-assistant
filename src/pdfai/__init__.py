"""Open PDF AI Assistant.

Build specialized AI assistants over your own PDF documents, with
swappable LLM providers (OpenAI, Anthropic, Gemini) and swappable
embedding backends.
"""

from .assistant import PDFAssistant
from .pdf_loader import load_pdf_text, extract_pages
from .chunking import chunk_text
from .vectorstore import InMemoryVectorStore

__version__ = "0.1.0"

__all__ = [
    "PDFAssistant",
    "load_pdf_text",
    "extract_pages",
    "chunk_text",
    "InMemoryVectorStore",
]
