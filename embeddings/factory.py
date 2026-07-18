"""
factory.py

Selects and constructs the configured embedding provider based on the
EMBEDDING_PROVIDER environment variable.

This is the ONLY module in the entire application that knows which
concrete embedding provider classes exist. Every other module (the
ingestion pipeline, FAISS vector store, retriever, Streamlit UI) calls
`get_embedding_provider()` and receives a ready-to-use LangChain
`Embeddings` client - it never imports a concrete provider class.

Adding a new provider (OpenAI, Voyage AI, Cohere, ...) only requires:
    1. Creating a new `BaseEmbeddingProvider` subclass in its own file
       (e.g. `embeddings/openai_provider.py`).
    2. Registering it in `_PROVIDER_REGISTRY` below.
No other file in the project needs to change - this is the Open/Closed
Principle in practice: the factory is open for extension (register a
new class) but closed for modification (no existing branch/if-else
needs to change).
"""

from __future__ import annotations

import logging
import os
from typing import Dict, Optional, Type

from langchain_core.embeddings import Embeddings

from embeddings.base import BaseEmbeddingProvider, EmbeddingProviderError
from embeddings.gemini_provider import GeminiEmbeddingProvider, MissingAPIKeyError
from embeddings.sentence_transformer_provider import ModelLoadError, SentenceTransformerEmbeddingProvider


def _is_gemini_fallback_error(exc: Exception) -> bool:
    """Return True when an exception indicates Gemini should be retried via a local fallback."""
    message = str(exc).lower()
    return any(
        indicator in message
        for indicator in (
            "429",
            "quota",
            "rate limit",
            "resource exhausted",
            "exceeded",
            "temporarily unavailable",
            "too many requests",
            "service unavailable",
            "internal error",
            "backend error",
            "retry",
        )
    )

logger = logging.getLogger(__name__)

DEFAULT_PROVIDER = "gemini"

# Registry mapping an EMBEDDING_PROVIDER value -> provider class.
# This dict is the single "switch" in the whole codebase. Adding a
# provider means adding one line here (plus its own file) - never
# touching ingestion, vector_store, retrieval, or app.py.
_PROVIDER_REGISTRY: Dict[str, Type[BaseEmbeddingProvider]] = {
    GeminiEmbeddingProvider.provider_name: GeminiEmbeddingProvider,
    SentenceTransformerEmbeddingProvider.provider_name: SentenceTransformerEmbeddingProvider,
}


class UnknownEmbeddingProviderError(EmbeddingProviderError):
    """Raised when EMBEDDING_PROVIDER does not match a registered provider."""


def _resolve_provider_name(provider_name: Optional[str]) -> str:
    """Resolve the effective provider name from an override or the environment.

    Args:
        provider_name: Optional explicit provider name. If None, falls
            back to the EMBEDDING_PROVIDER environment variable, and
            finally to DEFAULT_PROVIDER.

    Returns:
        A normalized (stripped, lower-cased) provider name.
    """
    raw_name = provider_name or os.getenv("EMBEDDING_PROVIDER", DEFAULT_PROVIDER)
    return raw_name.strip().lower()


def _get_provider_instance(provider_name: Optional[str] = None) -> BaseEmbeddingProvider:
    """Resolve a provider name to an instantiated (not yet built) provider.

    Instantiating a provider is always cheap and side-effect free (no
    network calls, no API key checks) - that validation happens lazily
    inside `build()`. This lets callers cheaply inspect `describe()`
    without paying the cost of constructing the real embeddings client.

    Args:
        provider_name: Optional explicit provider name override.

    Returns:
        An instantiated BaseEmbeddingProvider subclass.

    Raises:
        UnknownEmbeddingProviderError: If the resolved name doesn't
            match any registered provider.
    """
    resolved_name = _resolve_provider_name(provider_name)
    provider_class = _PROVIDER_REGISTRY.get(resolved_name)

    if provider_class is None:
        available = ", ".join(sorted(_PROVIDER_REGISTRY))
        raise UnknownEmbeddingProviderError(
            f"Unknown EMBEDDING_PROVIDER '{resolved_name}'. "
            f"Available providers: {available}."
        )

    return provider_class()


def get_embedding_provider(provider_name: Optional[str] = None) -> Embeddings:
    """Build the configured embedding client.

    This is the single entry point the rest of the application should
    use to obtain an embeddings client - e.g.:

        from embeddings import get_embedding_provider
        embedding_client = get_embedding_provider()

    Args:
        provider_name: Optional explicit provider name (e.g. "gemini",
            "local"). If omitted, resolved from the EMBEDDING_PROVIDER
            environment variable, defaulting to "gemini".

    Returns:
        A configured object implementing the LangChain `Embeddings`
        interface (`embed_documents`, `embed_query`), ready to pass
        into FAISS or any other LangChain-compatible vector store.

    Raises:
        UnknownEmbeddingProviderError: If the resolved provider name
            does not match any registered provider.
        EmbeddingProviderError: If the selected provider's own
            configuration is invalid (e.g. missing API key, missing
            local-model dependencies).
    """
    effective_provider_name = provider_name or os.getenv("EMBEDDING_PROVIDER")
    provider = _get_provider_instance(effective_provider_name)
    logger.info("Selected embedding provider: %s", provider.describe())

    try:
        return provider.build()
    except (ModelLoadError, MissingAPIKeyError) as exc:
        if effective_provider_name == GeminiEmbeddingProvider.provider_name:
            raise

        logger.warning(
            "Primary embedding provider '%s' failed (%s). Falling back to Gemini.",
            effective_provider_name,
            exc,
        )
        fallback_provider = GeminiEmbeddingProvider()
        logger.info("Falling back to embedding provider: %s", fallback_provider.describe())
        return fallback_provider.build()
    except Exception as exc:  # noqa: BLE001 - allow provider-specific retry logic
        if effective_provider_name == GeminiEmbeddingProvider.provider_name:
            raise

        if not _is_gemini_fallback_error(exc):
            raise

        logger.warning(
            "Gemini embedding provider hit a provider-side limit (%s). Falling back to local embeddings.",
            exc,
        )
        fallback_provider = SentenceTransformerEmbeddingProvider()
        logger.info("Falling back to embedding provider: %s", fallback_provider.describe())
        return fallback_provider.build()


def get_active_provider_name(provider_name: Optional[str] = None) -> str:
    """Return the resolved provider name, without building a client.

    Args:
        provider_name: Optional explicit provider name override.

    Returns:
        The resolved, normalized provider name (e.g. "gemini").
    """
    return _resolve_provider_name(provider_name)


def describe_active_provider(provider_name: Optional[str] = None) -> str:
    """Return a human-readable label for the configured provider.

    Useful for displaying which embedding provider/model powered a
    knowledge base build (e.g. in the Streamlit summary UI) without
    needing to build the actual, potentially expensive or network-bound,
    embeddings client.

    Args:
        provider_name: Optional explicit provider name override.

    Returns:
        A string of the form "<provider_name> (<model_name>)", e.g.
        "gemini (models/gemini-embedding-001)".

    Raises:
        UnknownEmbeddingProviderError: If the resolved provider name
            does not match any registered provider.
    """
    return _get_provider_instance(provider_name).describe()
