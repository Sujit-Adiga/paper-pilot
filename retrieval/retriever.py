"""
retriever.py

Responsible for querying an already-built FAISS knowledge base:
loading the index from disk, embedding a user's natural language
question, running a similarity search, and returning structured,
scored results.

This module has a single responsibility: query text + saved index ->
ranked list of relevant chunks. It does NOT generate answers with an
LLM, use prompt templates, or maintain any conversation state - that
is explicitly out of scope for this milestone.

It reuses the `embeddings` package and `ingestion.vector_store` module
rather than duplicating embedding/FAISS-loading logic. Critically, it
has NO knowledge of which embedding provider is active (Gemini, a
local model, or anything else) - it only calls
`embeddings.get_embedding_provider()` and uses whatever LangChain
`Embeddings` client comes back. Switching providers via the
EMBEDDING_PROVIDER environment variable requires no change here.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from embeddings import get_embedding_provider
from ingestion.vector_store import DEFAULT_INDEX_DIR, load_faiss_index

logger = logging.getLogger(__name__)

DEFAULT_TOP_K = 4


class KnowledgeBaseNotFoundError(Exception):
    """Raised when no FAISS index exists at the expected location."""


@dataclass
class RetrievedChunk:
    """A single retrieved chunk with its source metadata and score.

    Attributes:
        text: The chunk's text content.
        source_file: Name of the PDF the chunk originated from.
        page_number: 1-indexed page number the chunk originated from.
        chunk_index: Index of this chunk within its source page.
        similarity_score: A similarity score in (0, 1], where values
            closer to 1.0 indicate a closer semantic match.
    """

    text: str
    source_file: str
    page_number: int
    chunk_index: int
    similarity_score: float


def knowledge_base_exists(index_dir: str = DEFAULT_INDEX_DIR) -> bool:
    """Check whether a FAISS index has already been built and saved.

    Args:
        index_dir: Directory where the FAISS index is expected.

    Returns:
        True if both the FAISS index file and its metadata store are
        present on disk, False otherwise.
    """
    index_path = Path(index_dir)
    return (index_path / "index.faiss").exists() and (index_path / "index.pkl").exists()


def _distance_to_similarity(distance: float) -> float:
    """Convert a raw FAISS L2 distance into a bounded similarity score.

    FAISS's `similarity_search_with_score` returns a raw L2 distance,
    where a SMALLER value means a closer match. This helper converts
    that into a score in (0, 1] where a LARGER value means a closer
    match, which is more intuitive to display in a UI.

    Args:
        distance: Raw L2 distance returned by FAISS (>= 0).

    Returns:
        A similarity score in (0, 1], where 1.0 is a perfect match.
    """
    return 1.0 / (1.0 + max(distance, 0.0))


def _load_index(
    index_dir: str,
    embeddings_client: Optional[Embeddings] = None,
) -> FAISS:
    """Load the FAISS index for querying, raising a clear error if missing.

    Args:
        index_dir: Directory where the FAISS index is stored.
        embeddings_client: Optional embeddings client to use when loading
            the index. If omitted, the configured provider is used.

    Returns:
        The loaded FAISS vector store instance.

    Raises:
        KnowledgeBaseNotFoundError: If no index exists at index_dir.
    """
    if not knowledge_base_exists(index_dir):
        raise KnowledgeBaseNotFoundError(
            f"No knowledge base found at '{index_dir}'. "
            "Build one first by uploading PDFs and clicking 'Build Knowledge Base'."
        )

    active_embeddings_client = embeddings_client or get_embedding_provider()
    return load_faiss_index(active_embeddings_client, index_dir=index_dir)


def get_retriever(
    index_dir: str = DEFAULT_INDEX_DIR,
    k: int = DEFAULT_TOP_K,
    embeddings_client: Optional[Embeddings] = None,
):
    """Build a LangChain retriever backed by the saved FAISS index.

    Exposed as a standard LangChain `VectorStoreRetriever` so it can
    be reused directly in a future RAG chain (e.g. `RetrievalQA`)
    without changing this module - even though this milestone only
    uses it for raw similarity search via `retrieve_relevant_chunks`.

    Args:
        index_dir: Directory where the FAISS index is stored.
        k: Number of top results the retriever should return.
        embeddings_client: Optional embeddings client to use when loading
            the index. If omitted, the configured provider is used.

    Returns:
        A LangChain VectorStoreRetriever instance.

    Raises:
        KnowledgeBaseNotFoundError: If no index exists at index_dir.
        EmbeddingProviderError: If the active embedding provider's
            configuration is invalid (e.g. missing API key or local
            model dependency), raised by
            `embeddings.get_embedding_provider`.
    """
    index = _load_index(index_dir, embeddings_client=embeddings_client)
    return index.as_retriever(search_kwargs={"k": k})


def _build_retrieved_chunks(
    results: List[Tuple[Document, float]],
) -> List[RetrievedChunk]:
    """Convert raw FAISS similarity results into RetrievedChunk objects.

    Args:
        results: A list of (document, distance) pairs returned by the
            FAISS vector store.

    Returns:
        A list of RetrievedChunk objects with normalized similarity scores.
    """
    retrieved_chunks: List[RetrievedChunk] = []
    for document, distance in results:
        metadata = document.metadata or {}
        retrieved_chunks.append(
            RetrievedChunk(
                text=document.page_content,
                source_file=metadata.get("source_file", "Unknown"),
                page_number=metadata.get("page_number", -1),
                chunk_index=metadata.get("chunk_index", -1),
                similarity_score=_distance_to_similarity(distance),
            )
        )
    return retrieved_chunks


def _candidate_pool_size(index: FAISS, k: int) -> int:
    """Return enough candidates to allow reliable local metadata filtering."""
    return max(k, len(index.index_to_docstore_id))


def retrieve_relevant_chunks(
    query: str,
    k: int = DEFAULT_TOP_K,
    index_dir: str = DEFAULT_INDEX_DIR,
    embeddings_client: Optional[Embeddings] = None,
) -> List[RetrievedChunk]:
    """Retrieve the top-k most semantically relevant chunks for a query.

    Loads the FAISS index from disk, embeds the query, performs a
    similarity search, and returns structured, scored results. This
    function performs retrieval ONLY - it does not call an LLM and
    does not generate an answer.

    Args:
        query: Natural language question or search text.
        k: Number of top matching chunks to retrieve.
        index_dir: Directory where the FAISS index is stored.
        embeddings_client: Optional embeddings client to use when loading
            the index. If omitted, the configured provider is used.

    Returns:
        A list of RetrievedChunk objects, ordered from most to least
        relevant. Returns an empty list if the index has no matches.

    Raises:
        ValueError: If the query is empty or whitespace only, or if
            k is not a positive integer.
        KnowledgeBaseNotFoundError: If no index exists at index_dir.
        EmbeddingProviderError: If the active embedding provider's
            configuration is invalid (e.g. missing API key or local
            model dependency), raised by
            `embeddings.get_embedding_provider`.
    """
    if not query or not query.strip():
        raise ValueError("Query must not be empty.")
    if k <= 0:
        raise ValueError("k must be a positive integer.")

    index = _load_index(index_dir, embeddings_client=embeddings_client)

    logger.info("Running similarity search for query: %r (k=%d)", query, k)
    results = index.similarity_search_with_score(query, k=k)
    retrieved_chunks = _build_retrieved_chunks(results)

    logger.info("Retrieved %d chunk(s) for query", len(retrieved_chunks))
    return retrieved_chunks


def retrieve_document_chunks(
    query: str,
    source_file: str,
    k: int = DEFAULT_TOP_K,
    index_dir: str = DEFAULT_INDEX_DIR,
    embeddings_client: Optional[Embeddings] = None,
) -> List[RetrievedChunk]:
    """Retrieve the top-k semantically relevant chunks for a specific document.

    The search is constrained to chunks whose metadata includes the selected
    `source_file`. When the active FAISS backend supports metadata filtering,
    this is applied directly in the similarity search call; otherwise the
    function falls back to a broader candidate pool and filters results
    locally to preserve semantic ranking.

    Args:
        query: Natural language question or search text.
        source_file: The document name to restrict retrieval to.
        k: Number of matching chunks to return.
        index_dir: Directory where the FAISS index is stored.
        embeddings_client: Optional embeddings client to use when loading
            the index. If omitted, the configured provider is used.

    Returns:
        A list of RetrievedChunk objects ordered from most to least relevant.

    Raises:
        ValueError: If the query is empty, the source file is empty, or
            k is not a positive integer.
        KnowledgeBaseNotFoundError: If no index exists at index_dir.
        EmbeddingProviderError: If the active embedding provider's
            configuration is invalid (e.g. missing API key or local
            model dependency), raised by
            `embeddings.get_embedding_provider`.
    """
    if not query or not query.strip():
        raise ValueError("Query must not be empty.")
    if not source_file or not source_file.strip():
        raise ValueError("source_file must not be empty.")
    if k <= 0:
        raise ValueError("k must be a positive integer.")

    normalized_source_file = source_file.strip()
    index = _load_index(index_dir, embeddings_client=embeddings_client)

    logger.info(
        "Running document-scoped similarity search for query: %r (source_file=%r, k=%d)",
        query,
        normalized_source_file,
        k,
    )

    candidate_pool = _candidate_pool_size(index, k)
    try:
        results = index.similarity_search_with_score(
            query,
            k=k,
            filter={"source_file": normalized_source_file},
            fetch_k=candidate_pool,
        )
        retrieved_chunks = _build_retrieved_chunks(results)
    except TypeError:
        logger.info(
            "Metadata filtering is not supported by the active FAISS backend; falling back to post-filtering."
        )
        results = index.similarity_search_with_score(query, k=candidate_pool)
        retrieved_chunks = [
            chunk
            for chunk in _build_retrieved_chunks(results)
            if chunk.source_file == normalized_source_file
        ]

    retrieved_chunks = retrieved_chunks[:k]
    logger.info(
        "Retrieved %d chunk(s) for document '%s'",
        len(retrieved_chunks),
        source_file,
    )
    return retrieved_chunks
