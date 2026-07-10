"""
stats.py

Responsible for computing summary statistics about a completed
knowledge-base build: how many files/pages/chunks were processed,
what chunking configuration was used, which embedding model was
used, and where the resulting index was saved.

This module has a single responsibility: pipeline artifacts (pages,
chunks, config values) -> a KnowledgeBaseStats object. It does not
render any UI and has no Streamlit dependency, keeping it reusable
and independently testable, in line with the rest of the `ingestion`
package.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

from ingestion.chunker import TextChunk
from ingestion.pdf_loader import PageDocument


@dataclass
class KnowledgeBaseStats:
    """Summary statistics describing a completed knowledge-base build.

    Attributes:
        num_files: Number of PDF files uploaded/processed.
        num_pages: Total number of pages successfully extracted.
        num_chunks: Total number of text chunks created.
        average_chunk_length: Average chunk length, in characters.
        chunk_size: Configured maximum chunk size (characters) used
            by the text splitter.
        chunk_overlap: Configured chunk overlap (characters) used by
            the text splitter.
        embedding_model: Name/identifier of the embedding model used.
        vector_db_type: Name of the vector database backend used.
        index_dir: Local directory where the vector index was saved.
    """

    num_files: int
    num_pages: int
    num_chunks: int
    average_chunk_length: float
    chunk_size: int
    chunk_overlap: int
    embedding_model: str
    vector_db_type: str
    index_dir: str


def compute_knowledge_base_stats(
    num_files: int,
    pages: List[PageDocument],
    chunks: List[TextChunk],
    chunk_size: int,
    chunk_overlap: int,
    embedding_model: str,
    index_dir: str,
    vector_db_type: str = "FAISS",
) -> KnowledgeBaseStats:
    """Compute summary statistics for a completed ingestion run.

    Args:
        num_files: Number of PDF files uploaded/processed.
        pages: List of PageDocument objects produced by the loader.
        chunks: List of TextChunk objects produced by the chunker.
        chunk_size: Maximum chunk size (characters) used for splitting.
        chunk_overlap: Chunk overlap (characters) used for splitting.
        embedding_model: Name/identifier of the embedding model used.
        index_dir: Local directory where the vector index was saved.
        vector_db_type: Name of the vector database backend used.
            Defaults to "FAISS".

    Returns:
        A populated KnowledgeBaseStats instance.
    """
    num_chunks = len(chunks)
    average_chunk_length = (
        sum(len(chunk.text) for chunk in chunks) / num_chunks if num_chunks > 0 else 0.0
    )

    return KnowledgeBaseStats(
        num_files=num_files,
        num_pages=len(pages),
        num_chunks=num_chunks,
        average_chunk_length=round(average_chunk_length, 1),
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        embedding_model=embedding_model,
        vector_db_type=vector_db_type,
        index_dir=index_dir,
    )
