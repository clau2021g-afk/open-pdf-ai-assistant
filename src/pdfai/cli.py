"""Command-line interface for Open PDF AI Assistant.

Usage:
    pdfai ask document.pdf "What does this contract say about termination?"
    pdfai ask document.pdf "..." --embedder openai --llm anthropic
"""

from __future__ import annotations

import argparse
import sys
from typing import Optional

from .assistant import PDFAssistant
from .embeddings.base import EmbeddingProvider
from .llm.base import LLMProvider

_EMBEDDER_CHOICES = ("local", "openai", "gemini")
_LLM_CHOICES = ("openai", "anthropic", "gemini")


def _build_embedder(name: str) -> EmbeddingProvider:
    if name == "local":
        from .embeddings.local import LocalEmbeddings

        return LocalEmbeddings()
    if name == "openai":
        from .embeddings.openai_embeddings import OpenAIEmbeddings

        return OpenAIEmbeddings()
    if name == "gemini":
        from .embeddings.gemini_embeddings import GeminiEmbeddings

        return GeminiEmbeddings()
    raise ValueError(f"Unknown embedder: {name}")


def _build_llm(name: str) -> LLMProvider:
    if name == "openai":
        from .llm.openai_llm import OpenAILLM

        return OpenAILLM()
    if name == "anthropic":
        from .llm.anthropic_llm import AnthropicLLM

        return AnthropicLLM()
    if name == "gemini":
        from .llm.gemini_llm import GeminiLLM

        return GeminiLLM()
    raise ValueError(f"Unknown LLM provider: {name}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pdfai",
        description="Build specialized AI assistants over your own PDF documents.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    ask_parser = subparsers.add_parser("ask", help="Ask a question about one or more PDF files.")
    ask_parser.add_argument("pdfs", nargs="+", help="Path(s) to the PDF file(s) to ingest.")
    ask_parser.add_argument("question", help="The question to ask about the document(s).")
    ask_parser.add_argument(
        "--embedder",
        choices=_EMBEDDER_CHOICES,
        default="local",
        help="Embedding backend to use (default: local, no API key required).",
    )
    ask_parser.add_argument(
        "--llm",
        choices=_LLM_CHOICES,
        default="openai",
        help="LLM provider to use for answer generation (default: openai).",
    )
    ask_parser.add_argument(
        "--top-k",
        type=int,
        default=4,
        help="Number of chunks to retrieve as context (default: 4).",
    )

    return parser


def main(argv: Optional[list] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "ask":
        try:
            embedder = _build_embedder(args.embedder)
            llm = _build_llm(args.llm)
        except (ImportError, ValueError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1

        assistant = PDFAssistant(embedder=embedder, llm=llm, top_k=args.top_k)

        for pdf_path in args.pdfs:
            count = assistant.ingest(pdf_path)
            print(f"Ingested {pdf_path}: {count} chunks indexed.", file=sys.stderr)

        answer = assistant.ask(args.question)
        print(answer)
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    sys.exit(main())
