"""Tests for PDFAssistant using fake, dependency-free providers.

These tests never call any real API and never require API keys: they
use small fake EmbeddingProvider / LLMProvider implementations so the
retrieval-and-generation flow can be verified in CI with no network
access and no secrets.
"""

from typing import List, Optional, Sequence

import pytest

from pdfai.assistant import PDFAssistant
from pdfai.embeddings.base import EmbeddingProvider
from pdfai.llm.base import LLMProvider


class FakeEmbeddings(EmbeddingProvider):
    """Deterministic fake embedder: encodes a text as a bag-of-words vector
    over a small fixed vocabulary, so similarity is meaningful in tests."""

    VOCAB = ["cat", "dog", "invoice", "termination", "refund", "warranty"]

    def embed(self, texts: Sequence[str]) -> List[List[float]]:
        vectors = []
        for text in texts:
            lowered = text.lower()
            vectors.append([float(lowered.count(word)) for word in self.VOCAB])
        return vectors


class FakeLLM(LLMProvider):
    """Fake LLM that just echoes back the context it was given, so tests
    can assert on what context retrieval actually surfaced."""

    def __init__(self):
        self.last_prompt: Optional[str] = None
        self.last_system: Optional[str] = None

    def generate(self, prompt: str, system: Optional[str] = None) -> str:
        self.last_prompt = prompt
        self.last_system = system
        return f"FAKE_ANSWER::{prompt}"


@pytest.fixture
def sample_pdf(tmp_path):
    from pypdf import PdfWriter

    pdf_path = tmp_path / "policy.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    with open(pdf_path, "wb") as f:
        writer.write(f)
    return pdf_path


def test_ask_without_ingest_raises():
    assistant = PDFAssistant(embedder=FakeEmbeddings(), llm=FakeLLM())
    with pytest.raises(RuntimeError):
        assistant.ask("anything")


def test_ingest_indexes_chunks_and_tracks_files(sample_pdf, monkeypatch):
    assistant = PDFAssistant(embedder=FakeEmbeddings(), llm=FakeLLM())

    # Blank PDFs have no extractable text, so patch load_pdf_text for this
    # unit test to exercise ingestion end-to-end without needing OCR.
    monkeypatch.setattr(
        "pdfai.assistant.load_pdf_text",
        lambda path: "This contract covers warranty and termination and refund terms.",
    )

    chunk_count = assistant.ingest(sample_pdf)
    assert chunk_count >= 1
    assert str(sample_pdf) in assistant.ingested_files
    assert len(assistant.store) == chunk_count


def test_ask_retrieves_relevant_context_and_calls_llm(sample_pdf, monkeypatch):
    fake_llm = FakeLLM()
    assistant = PDFAssistant(embedder=FakeEmbeddings(), llm=fake_llm, top_k=1)

    monkeypatch.setattr(
        "pdfai.assistant.load_pdf_text",
        lambda path: "This document is about cat adoption.\f"
        "This document is about invoice refund policy.",
    )
    assistant.ingest(sample_pdf)

    answer = assistant.ask("What is the refund policy?")

    assert answer.startswith("FAKE_ANSWER::")
    assert "invoice refund policy" in fake_llm.last_prompt
    assert fake_llm.last_system == assistant.system_prompt


def test_retrieve_returns_records_without_calling_llm(sample_pdf, monkeypatch):
    assistant = PDFAssistant(embedder=FakeEmbeddings(), llm=FakeLLM(), top_k=2)
    monkeypatch.setattr(
        "pdfai.assistant.load_pdf_text",
        lambda path: "cat cat cat.\fdog dog dog.\ftermination termination.",
    )
    assistant.ingest(sample_pdf)

    records = assistant.retrieve("Tell me about cats", top_k=1)
    assert len(records) == 1
    assert "cat" in records[0].text.lower()
