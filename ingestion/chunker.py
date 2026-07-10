"""
chunker.py

Responsible for splitting extracted page text into smaller, meaningful
chunks suitable for embedding. Uses LangChain's
RecursiveCharacterTextSplitter under the hood.

This module has a single responsibility: text -> list of chunks (with
metadata carried over from the source page). It does not know about
PDFs, embeddings, or vector stores.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List

try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except ImportError:  # pragma: no cover - compatibility for older LangChain installs
    from langchain.text_splitter import RecursiveCharacterTextSplitter

from ingestion.pdf_loader import PageDocument

logger = logging.getLogger(__name__)

DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 150


@dataclass
class TextChunk:
    """Represents a single chunk of text ready for embedding.

    Attributes:
        text: The chunk's text content.
        source_file: Name of the PDF the chunk originated from.
        page_number: 1-indexed page number the chunk originated from.
        chunk_index: Index of this chunk within its source page.
    """

    text: str
    source_file: str
    page_number: int
    chunk_index: int


def split_pages_into_chunks(
    pages: List[PageDocument],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> List[TextChunk]:
    """Split a list of page documents into overlapping text chunks.

    Empty pages (no extractable text) are skipped automatically.

    Args:
        pages: List of PageDocument objects, typically produced by
            `pdf_loader.extract_pages_from_multiple_pdfs`.
        chunk_size: Maximum number of characters per chunk.
        chunk_overlap: Number of overlapping characters between
            consecutive chunks, used to preserve context across chunk
            boundaries.

    Returns:
        A list of TextChunk objects across all input pages.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    all_chunks: List[TextChunk] = []

    for page in pages:
        if not page.text:
            continue

        page_chunks = splitter.split_text(page.text)
        for chunk_index, chunk_text in enumerate(page_chunks):
            all_chunks.append(
                TextChunk(
                    text=chunk_text,
                    source_file=page.source_file,
                    page_number=page.page_number,
                    chunk_index=chunk_index,
                )
            )

    logger.info(
        "Split %d page(s) into %d chunk(s) (chunk_size=%d, overlap=%d)",
        len(pages),
        len(all_chunks),
        chunk_size,
        chunk_overlap,
    )
    return all_chunks
