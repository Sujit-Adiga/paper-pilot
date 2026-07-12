"""
base.py

Defines the abstract interface every embedding provider must implement,
and the exception hierarchy shared by all providers.

This is the ONLY contract the rest of the application depends on. As
long as a provider's `build()` method returns an object implementing
LangChain's `Embeddings` interface (`embed_documents`, `embed_query`),
it can be dropped into FAISS, the retriever, or any future LangChain
chain without any of that code changing.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from langchain_core.embeddings import Embeddings


class EmbeddingProviderError(Exception):
    """Base exception for all embedding provider configuration errors.

    Concrete providers should raise a subclass of this (or this class
    directly) so that calling code can catch failures generically
    without needing to know which provider is active.
    """


class BaseEmbeddingProvider(ABC):
    """Abstract base class for all embedding providers.

    Each concrete provider is responsible for:
        - Validating its own configuration (API keys, local model
          files, etc.) - lazily, inside `build()`.
        - Constructing and returning a LangChain-compatible
          `Embeddings` client.

    Downstream code (ingestion, FAISS, retrieval, the UI) only ever
    depends on the `Embeddings` interface returned by `build()` and on
    the metadata exposed here (`provider_name`, `model_name`) - never
    on a specific provider implementation. This is what allows a new
    provider to be added by creating a single new file, with zero
    changes anywhere else in the application.
    """

    #: Short, unique, lower-case identifier used in EMBEDDING_PROVIDER
    #: and as the registry key in factory.py. Must be overridden by
    #: every concrete subclass.
    provider_name: str = "base"

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Return the specific model identifier this instance is configured with.

        Returns:
            A human-readable model identifier (e.g. "models/gemini-embedding-001"
            or "BAAI/bge-small-en-v1.5").
        """
        raise NotImplementedError

    @abstractmethod
    def build(self) -> Embeddings:
        """Construct and return a configured LangChain Embeddings client.

        Implementations should validate their own configuration here
        (not in `__init__`) so that simply instantiating a provider
        (e.g. to read its `describe()`) never triggers network calls,
        API key checks, or model downloads.

        Returns:
            An object implementing the LangChain `Embeddings` interface
            (`embed_documents`, `embed_query`).

        Raises:
            EmbeddingProviderError: If required configuration (API
                keys, model files, dependencies, etc.) is missing or
                invalid.
        """
        raise NotImplementedError

    def describe(self) -> str:
        """Return a short human-readable label for logs and the UI.

        Returns:
            A string of the form "<provider_name> (<model_name>)".
        """
        return f"{self.provider_name} ({self.model_name})"
