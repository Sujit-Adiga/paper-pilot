"""
Ingestion package.

Contains all modules responsible for turning raw PDF files into a
searchable FAISS vector knowledge base:

    pdf_loader   -> extract raw text from PDF files
    chunker      -> split text into overlapping chunks
    vector_store -> build/save/load the FAISS index
    stats        -> compute post-build knowledge base summary statistics

Embedding provider selection is NOT handled here - it lives in the
top-level `embeddings` package. `vector_store.py` accepts any object
implementing LangChain's `Embeddings` interface, obtained via
`embeddings.get_embedding_provider()`, and has no knowledge of which
concrete provider (Gemini, a local model, or anything else) is active.
"""
