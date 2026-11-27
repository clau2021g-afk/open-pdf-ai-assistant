"""Basic usage example for Open PDF AI Assistant.

This ingests the sample PDF in examples/sample_docs/ and asks it a
question, using local (free, offline) embeddings and an LLM provider
chosen via the PDFAI_LLM environment variable.

Run it with:
    pip install open-pdf-ai-assistant[local,openai]   # or [anthropic] / [gemini]
    export OPENAI_API_KEY=...                          # or ANTHROPIC_API_KEY / GOOGLE_API_KEY
    python examples/basic_usage.py
"""

from __future__ import annotations

import os
from pathlib import Path

from pdfai import PDFAssistant
from pdfai.embeddings.local import LocalEmbeddings

SAMPLE_PDF = Path(__file__).parent / "sample_docs" / "sample_policy.pdf"


def build_llm():
    """Pick an LLM provider based on the PDFAI_LLM env var (default: openai)."""
    provider = os.environ.get("PDFAI_LLM", "openai")

    if provider == "openai":
        from pdfai.llm.openai_llm import OpenAILLM

        return OpenAILLM()
    if provider == "anthropic":
        from pdfai.llm.anthropic_llm import AnthropicLLM

        return AnthropicLLM()
    if provider == "gemini":
        from pdfai.llm.gemini_llm import GeminiLLM

        return GeminiLLM()

    raise ValueError(f"Unknown PDFAI_LLM provider: {provider}")


def main() -> None:
    assistant = PDFAssistant(
        embedder=LocalEmbeddings(),  # free, runs locally, no API key
        llm=build_llm(),
    )

    chunks_indexed = assistant.ingest(SAMPLE_PDF)
    print(f"Indexed {chunks_indexed} chunk(s) from {SAMPLE_PDF.name}\n")

    questions = [
        "How many days does the warranty last?",
        "How much notice is required to terminate the agreement?",
    ]
    for question in questions:
        print(f"Q: {question}")
        print(f"A: {assistant.ask(question)}\n")


if __name__ == "__main__":
    main()
