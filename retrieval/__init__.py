"""
Retrieval package.

Contains all modules responsible for querying an already-built FAISS
knowledge base:

    retriever -> load the FAISS index, run similarity search, and
                 return scored, structured results for the UI.
    document_retriever -> list the source documents currently indexed
                          in the FAISS store.

This package intentionally does NOT generate answers with an LLM. It
only performs semantic retrieval over the vector store built by the
`ingestion` package.
"""

from retrieval.document_retriever import DocumentRetriever

__all__ = ["DocumentRetriever"]
