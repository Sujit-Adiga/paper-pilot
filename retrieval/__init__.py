"""
Retrieval package.

Contains all modules responsible for querying an already-built FAISS
knowledge base:

    retriever -> load the FAISS index, run similarity search, and
                 return scored, structured results for the UI.

This package intentionally does NOT generate answers with an LLM. It
only performs semantic retrieval over the vector store built by the
`ingestion` package.
"""
