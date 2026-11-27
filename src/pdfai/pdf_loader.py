"""PDF loading and text extraction utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Union

from pypdf import PdfReader


@dataclass
class Page:
    """A single extracted page of text from a PDF."""

    number: int
    text: str


def extract_pages(pdf_path: Union[str, Path]) -> List[Page]:
    """Extract text from every page of a PDF file.

    Args:
        pdf_path: Path to a PDF file on disk.

    Returns:
        A list of :class:`Page` objects, one per page, in order.
        Pages that contain no extractable text (e.g. pure scanned
        images with no OCR layer) will have an empty string.

    Raises:
        FileNotFoundError: If ``pdf_path`` does not exist.
    """
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    reader = PdfReader(str(pdf_path))
    pages: List[Page] = []
    for index, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        pages.append(Page(number=index + 1, text=text))
    return pages


def load_pdf_text(pdf_path: Union[str, Path]) -> str:
    """Extract and concatenate all text from a PDF into a single string.

    Page breaks are preserved as a ``\\f`` (form feed) character so
    downstream chunking can still reason about page boundaries if needed.

    Args:
        pdf_path: Path to a PDF file on disk.

    Returns:
        The full extracted text of the document.
    """
    pages = extract_pages(pdf_path)
    return "\f".join(page.text for page in pages)
