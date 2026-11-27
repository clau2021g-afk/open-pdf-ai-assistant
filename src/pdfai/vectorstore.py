"""A minimal, dependency-light in-memory vector store.

This is intentionally simple: it keeps embeddings in memory and
performs brute-force cosine similarity search with numpy. That is
plenty fast for the typical low-ticket use case this project targets
(a handful of PDFs, thousands of chunks) and keeps the dependency
footprint small. Swap in FAISS, Chroma, or a managed vector DB behind
the same interface if you need to scale further.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class VectorRecord:
    """A stored chunk of text together with its embedding and metadata."""

    id: str
    text: str
    embedding: np.ndarray
    metadata: Dict[str, Any] = field(default_factory=dict)


class InMemoryVectorStore:
    """Brute-force cosine-similarity vector store, kept in process memory."""

    def __init__(self) -> None:
        self._records: List[VectorRecord] = []

    def add(
        self,
        ids: Sequence[str],
        texts: Sequence[str],
        embeddings: Sequence[Sequence[float]],
        metadatas: Optional[Sequence[Dict[str, Any]]] = None,
    ) -> None:
        """Add a batch of (id, text, embedding, metadata) records.

        Args:
            ids: Unique identifiers for each record.
            texts: The raw text each embedding represents.
            embeddings: The embedding vectors, one per text.
            metadatas: Optional per-record metadata dicts.

        Raises:
            ValueError: If the input sequences have mismatched lengths.
        """
        if not (len(ids) == len(texts) == len(embeddings)):
            raise ValueError("ids, texts, and embeddings must have the same length")
        if metadatas is not None and len(metadatas) != len(ids):
            raise ValueError("metadatas must have the same length as ids")

        for i, (rid, text, embedding) in enumerate(zip(ids, texts, embeddings)):
            metadata = metadatas[i] if metadatas is not None else {}
            self._records.append(
                VectorRecord(
                    id=rid,
                    text=text,
                    embedding=np.asarray(embedding, dtype=np.float32),
                    metadata=metadata,
                )
            )

    def search(self, query_embedding: Sequence[float], top_k: int = 4) -> List[Tuple[VectorRecord, float]]:
        """Return the ``top_k`` records most similar to ``query_embedding``.

        Args:
            query_embedding: The embedding vector to search for.
            top_k: Maximum number of results to return.

        Returns:
            A list of ``(record, similarity_score)`` tuples sorted by
            descending cosine similarity. ``similarity_score`` is in
            ``[-1.0, 1.0]``.
        """
        if not self._records:
            return []

        query = np.asarray(query_embedding, dtype=np.float32)
        query_norm = np.linalg.norm(query)
        if query_norm == 0:
            return []

        scored: List[Tuple[VectorRecord, float]] = []
        for record in self._records:
            rec_norm = np.linalg.norm(record.embedding)
            if rec_norm == 0:
                similarity = 0.0
            else:
                similarity = float(np.dot(query, record.embedding) / (query_norm * rec_norm))
            scored.append((record, similarity))

        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:top_k]

    def __len__(self) -> int:
        return len(self._records)

    def clear(self) -> None:
        """Remove all records from the store."""
        self._records = []
