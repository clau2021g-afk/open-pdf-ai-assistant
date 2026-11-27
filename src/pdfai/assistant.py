"""High-level PDFAssistant: ties together PDF loading, chunking,
embeddings, vector search, and LLM-based answer generation."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Union

from .chunking import chunk_text
from .embeddings.base import EmbeddingProvider
from .llm.base import LLMProvider
from .pdf_loader import load_pdf_text
from .vectorstore import InMemoryVectorStore, VectorRecord

DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful assistant that answers questions using ONLY the "
    "context provided below, which was extracted from the user's own "
    "documents. If the answer is not contained in the context, say so "
    "plainly instead of guessing."
)


class PDFAssistant:
    """A retrieval-augmented assistant specialized on a set of PDF documents.

    Example:
        >>> from pdfai import PDFAssistant
        >>> from pdfai.embeddings import LocalEmbeddings
        >>> from pdfai.llm import OpenAILLM
        >>>
        >>> assistant = PDFAssistant(
        ...     embedder=LocalEmbeddings(),
        ...     llm=OpenAILLM(),
        ... )
        >>> assistant.ingest("contract.pdf")
        >>> assistant.ask("What is the termination notice period?")
    """

    def __init__(
        self,
        embedder: EmbeddingProvider,
        llm: LLMProvider,
        chunk_size: int = 1000,
        chunk_overlap: int = 150,
        top_k: int = 4,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    ) -> None:
        self.embedder = embedder
        self.llm = llm
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.top_k = top_k
        self.system_prompt = system_prompt
        self.store = InMemoryVectorStore()
        self._ingested_files: List[str] = []

    def ingest(self, pdf_path: Union[str, Path]) -> int:
        """Load a PDF, chunk it, embed the chunks, and index them.

        Args:
            pdf_path: Path to the PDF file to ingest.

        Returns:
            The number of chunks that were added to the index.
        """
        pdf_path = Path(pdf_path)
        text = load_pdf_text(pdf_path)
        chunks = chunk_text(text, chunk_size=self.chunk_size, chunk_overlap=self.chunk_overlap)

        if not chunks:
            return 0

        texts = [chunk.text for chunk in chunks]
        embeddings = self.embedder.embed(texts)
        ids = [f"{pdf_path.name}::{chunk.index}" for chunk in chunks]
        metadatas = [{"source": pdf_path.name, "chunk_index": chunk.index} for chunk in chunks]

        self.store.add(ids=ids, texts=texts, embeddings=embeddings, metadatas=metadatas)
        self._ingested_files.append(str(pdf_path))
        return len(chunks)

    def retrieve(self, question: str, top_k: Optional[int] = None) -> List[VectorRecord]:
        """Return the chunks most relevant to ``question``, without calling an LLM."""
        query_embedding = self.embedder.embed_one(question)
        results = self.store.search(query_embedding, top_k=top_k or self.top_k)
        return [record for record, _score in results]

    def ask(self, question: str, top_k: Optional[int] = None) -> str:
        """Answer a question using retrieval-augmented generation over the
        ingested PDFs.

        Args:
            question: The user's natural-language question.
            top_k: Number of chunks to retrieve as context. Defaults to
                the value set on the assistant.

        Returns:
            The generated answer.

        Raises:
            RuntimeError: If no documents have been ingested yet.
        """
        if len(self.store) == 0:
            raise RuntimeError("No documents have been ingested yet. Call .ingest(path) first.")

        context_records = self.retrieve(question, top_k=top_k)
        context = "\n\n---\n\n".join(record.text for record in context_records)

        prompt = (
            f"Context from the user's documents:\n\n{context}\n\n"
            f"Question: {question}\n\n"
            "Answer the question using only the context above."
        )
        return self.llm.generate(prompt, system=self.system_prompt)

    @property
    def ingested_files(self) -> List[str]:
        """Paths of all PDFs ingested so far."""
        return list(self._ingested_files)
