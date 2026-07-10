"""
vector_store.py

Responsible for building a FAISS vector index from text chunks and
their embeddings, and for saving/loading that index to/from local
disk.

This module has a single responsibility: chunks + embeddings client
-> FAISS index on disk. It does not know about PDFs or chunking
logic, and it does not know or care which embedding PROVIDER produced
the `embeddings_client` it's given - it only depends on the generic
LangChain `Embeddings` interface (`embed_documents`/`embed_query`).
Provider selection is handled entirely by the `embeddings` package.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List

from langchain_community.docstore.document import Document
from langchain_community.vectorstores import FAISS
from langchain_core.embeddings import Embeddings

from ingestion.chunker import TextChunk

logger = logging.getLogger(__name__)

DEFAULT_INDEX_DIR = "vector_db"


def _chunks_to_documents(chunks: List[TextChunk]) -> List[Document]:
    """Convert TextChunk objects into LangChain Document objects.

    Args:
        chunks: List of TextChunk objects to convert.

    Returns:
        A list of LangChain Document objects with chunk text as
        page_content and source metadata attached.
    """
    documents: List[Document] = []
    for chunk in chunks:
        documents.append(
            Document(
                page_content=chunk.text,
                metadata={
                    "source_file": chunk.source_file,
                    "page_number": chunk.page_number,
                    "chunk_index": chunk.chunk_index,
                },
            )
        )
    return documents


def build_faiss_index(
    chunks: List[TextChunk],
    embeddings_client: Embeddings,
) -> FAISS:
    """Build a FAISS vector index from text chunks.

    Args:
        chunks: List of TextChunk objects to embed and index.
        embeddings_client: Any object implementing the LangChain
            `Embeddings` interface (e.g. as returned by
            `embeddings.get_embedding_provider()`), used to convert
            chunk text into vectors.

    Returns:
        A FAISS vector store instance containing all chunks.

    Raises:
        ValueError: If no chunks are provided.
    """
    if not chunks:
        raise ValueError("Cannot build a FAISS index from an empty list of chunks.")

    documents = _chunks_to_documents(chunks)
    logger.info("Building FAISS index from %d document chunk(s)...", len(documents))

    index = FAISS.from_documents(documents=documents, embedding=embeddings_client)
    logger.info("FAISS index built successfully.")
    return index


def save_faiss_index(index: FAISS, index_dir: str = DEFAULT_INDEX_DIR) -> None:
    """Persist a FAISS index to local disk.

    Args:
        index: The FAISS vector store to save.
        index_dir: Directory path where the index files will be
            written. Created if it does not already exist.
    """
    Path(index_dir).mkdir(parents=True, exist_ok=True)
    index.save_local(index_dir)
    logger.info("FAISS index saved to '%s'", index_dir)


def load_faiss_index(
    embeddings_client: Embeddings,
    index_dir: str = DEFAULT_INDEX_DIR,
) -> FAISS:
    """Load a previously saved FAISS index from local disk.

    Args:
        embeddings_client: Any object implementing the LangChain
            `Embeddings` interface. Must use the same provider/model
            that originally built the index, since embedding vectors
            from different models are not compatible.
        index_dir: Directory path where the index files are stored.

    Returns:
        The loaded FAISS vector store instance.

    Raises:
        FileNotFoundError: If the index directory does not exist.
    """
    if not Path(index_dir).exists():
        raise FileNotFoundError(f"No FAISS index found at '{index_dir}'.")

    logger.info("Loading FAISS index from '%s'", index_dir)
    return FAISS.load_local(
        index_dir,
        embeddings_client,
        allow_dangerous_deserialization=True,
    )
