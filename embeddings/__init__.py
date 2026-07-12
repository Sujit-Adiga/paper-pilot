"""
Embeddings package.

The ONLY package in this application responsible for choosing and
constructing an embedding provider. Every other module (ingestion,
vector_store, retrieval, app.py) imports `get_embedding_provider` from
here and receives a ready-to-use LangChain `Embeddings` client - none
of them import a concrete provider class directly, and none of them
need to change when the active provider changes.

    base.py                          -> BaseEmbeddingProvider ABC + EmbeddingProviderError
    gemini_provider.py                -> Google Gemini embeddings ("gemini")
    sentence_transformer_provider.py  -> local HuggingFace embeddings ("local")
    factory.py                        -> get_embedding_provider() and friends

Configuration:
    EMBEDDING_PROVIDER=gemini   (default) - uses Google Gemini embeddings.
                                             Requires GOOGLE_API_KEY.
    EMBEDDING_PROVIDER=local               - uses a local sentence-transformers
                                             model. Works offline after the
                                             first download. No API key needed.

To add a new provider (OpenAI, Voyage AI, Cohere, ...):
    1. Create `embeddings/<name>_provider.py` with a BaseEmbeddingProvider
       subclass implementing `model_name` and `build()`.
    2. Register it in `factory.py`'s `_PROVIDER_REGISTRY`.
No other file in the project needs to change.
"""

from embeddings.base import BaseEmbeddingProvider, EmbeddingProviderError
from embeddings.factory import (
    DEFAULT_PROVIDER,
    UnknownEmbeddingProviderError,
    describe_active_provider,
    get_active_provider_name,
    get_embedding_provider,
)
from embeddings.gemini_provider import DEFAULT_GEMINI_MODEL, GeminiEmbeddingProvider, MissingAPIKeyError
from embeddings.sentence_transformer_provider import (
    DEFAULT_LOCAL_MODEL,
    ModelLoadError,
    SentenceTransformerEmbeddingProvider,
)

__all__ = [
    "BaseEmbeddingProvider",
    "EmbeddingProviderError",
    "UnknownEmbeddingProviderError",
    "MissingAPIKeyError",
    "ModelLoadError",
    "GeminiEmbeddingProvider",
    "SentenceTransformerEmbeddingProvider",
    "DEFAULT_PROVIDER",
    "DEFAULT_GEMINI_MODEL",
    "DEFAULT_LOCAL_MODEL",
    "get_embedding_provider",
    "get_active_provider_name",
    "describe_active_provider",
]
