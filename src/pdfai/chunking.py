"""Text chunking utilities for splitting long documents into
retrieval-friendly pieces."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List


@dataclass
class Chunk:
    """A chunk of text with its position in the source document."""

    index: int
    text: str
    start_char: int
    end_char: int


def chunk_text(
    text: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 150,
) -> List[Chunk]:
    """Split text into overlapping chunks suitable for embedding.

    Splitting happens on whitespace boundaries where possible, so words
    are not cut in half. Chunks overlap so that context near a chunk
    boundary is not lost to retrieval.

    Args:
        text: The full text to split.
        chunk_size: Target maximum number of characters per chunk.
        chunk_overlap: Number of characters to overlap between
            consecutive chunks. Must be smaller than ``chunk_size``.

    Returns:
        A list of :class:`Chunk` objects covering the whole input text.

    Raises:
        ValueError: If ``chunk_size`` <= 0 or ``chunk_overlap`` < 0 or
            ``chunk_overlap`` >= ``chunk_size``.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer")
    if chunk_overlap < 0:
        raise ValueError("chunk_overlap must not be negative")
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    text = text.strip()
    if not text:
        return []

    chunks: List[Chunk] = []
    start = 0
    length = len(text)
    index = 0
    step = chunk_size - chunk_overlap

    while start < length:
        end = min(start + chunk_size, length)

        # Try not to cut a word in half: if we're not at the end of the
        # text, backtrack to the last whitespace within the window.
        if end < length:
            boundary = text.rfind(" ", start, end)
            if boundary > start:
                end = boundary

        piece = text[start:end].strip()
        if piece:
            chunks.append(Chunk(index=index, text=piece, start_char=start, end_char=end))
            index += 1

        if end >= length:
            break

        next_start = end - chunk_overlap
        # Guarantee forward progress even on pathological inputs.
        start = next_start if next_start > start else start + step

    return chunks
