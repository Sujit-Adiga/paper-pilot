"""
document_retriever.py

Provide document discovery over an existing FAISS knowledge base.

This module adds a retrieval-oriented capability for listing the
source files currently indexed in the vector store without changing
or replacing the existing similarity-based retriever.
"""

from __future__ import annotations

import logging
from typing import List, Optional

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from embeddings import get_embedding_provider
from ingestion.vector_store import DEFAULT_INDEX_DIR, load_faiss_index
from retrieval.retriever import KnowledgeBaseNotFoundError, knowledge_base_exists

logger = logging.getLogger(__name__)


class DocumentRetriever:
    """Discover indexed document source files from a persisted FAISS index."""

    def __init__(
        self,
        index_dir: str = DEFAULT_INDEX_DIR,
        embeddings_client: Optional[Embeddings] = None,
    ) -> None:
        """Initialize the retriever with the directory that stores the index.

        Args:
            index_dir: Directory containing the saved FAISS index.
            embeddings_client: Optional embeddings client to use when loading
                the index. If omitted, the configured provider is used.
        """
        self.index_dir = index_dir
        self.embeddings_client = embeddings_client

    def _load_index(self) -> FAISS:
        """Load the FAISS index for inspection.

        Raises:
            KnowledgeBaseNotFoundError: If no index exists at the configured path.
        """
        if not knowledge_base_exists(self.index_dir):
            raise KnowledgeBaseNotFoundError(
                f"No knowledge base found at '{self.index_dir}'."
            )

        embeddings_client = self.embeddings_client or get_embedding_provider()
        return load_faiss_index(embeddings_client, index_dir=self.index_dir)

    def list_documents(self) -> List[str]:
        """Return a sorted list of unique source files indexed in the FAISS store.

        Returns:
            A sorted list of unique `source_file` values discovered from the
            stored documents in the FAISS index.
        """
        index = self._load_index()

        document_ids = index.index_to_docstore_id.values()
        source_files = set()
        for document_id in document_ids:
            document = index.docstore.search(document_id)
            if not isinstance(document, Document):
                logger.warning("Skipping missing document for id '%s'", document_id)
                continue

            source_file = (document.metadata or {}).get("source_file")
            if source_file is not None:
                source_files.add(source_file)

        sorted_documents = sorted(source_files)
        logger.info(
            "Discovered %d document(s) in '%s'",
            len(sorted_documents),
            self.index_dir,
        )
        return sorted_documents
