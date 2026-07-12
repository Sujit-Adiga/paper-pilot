"""
sentence_transformer_provider.py

Embedding provider backed by a local HuggingFace Sentence Transformers
model, via langchain-huggingface's HuggingFaceEmbeddings.

Requires network access ONLY the first time a given model is used, to
download and cache its weights (default HuggingFace cache directory,
or wherever HF_HOME points). After that, embedding runs fully offline
with no API key and no external calls.
"""

from __future__ import annotations

import logging

from langchain_core.embeddings import Embeddings

from embeddings.base import BaseEmbeddingProvider, EmbeddingProviderError

logger = logging.getLogger(__name__)

DEFAULT_LOCAL_MODEL = "BAAI/bge-small-en-v1.5"


class ModelLoadError(EmbeddingProviderError):
    """Raised when the local sentence-transformers model cannot be loaded."""


class SentenceTransformerEmbeddingProvider(BaseEmbeddingProvider):
    """Embedding provider that wraps a local Sentence Transformers model.

    Attributes:
        provider_name: Registry key for this provider ("local").
    """

    provider_name = "local"

    def __init__(self, model_name: str = DEFAULT_LOCAL_MODEL) -> None:
        """Configure (but do not yet load) the local embeddings provider.

        Args:
            model_name: HuggingFace model identifier, e.g.
                "BAAI/bge-small-en-v1.5".
        """
        self._model_name = model_name

    @property
    def model_name(self) -> str:
        """Return the configured local model identifier."""
        return self._model_name

    def build(self) -> Embeddings:
        """Load and return a configured HuggingFaceEmbeddings client.

        Returns:
            A configured HuggingFaceEmbeddings instance (satisfies the
            LangChain `Embeddings` interface).

        Raises:
            ModelLoadError: If the required dependencies aren't
                installed, or the model itself fails to load (e.g. an
                invalid model name with no local cache and no network
                access).
        """
        try:
            from langchain_huggingface import HuggingFaceEmbeddings
        except ImportError as exc:
            raise ModelLoadError(
                "The 'langchain-huggingface' and 'sentence-transformers' packages "
                "are required for EMBEDDING_PROVIDER=local. Install them via "
                "requirements.txt."
            ) from exc

        logger.info("Loading local sentence-transformers model: %s", self._model_name)
        try:
            return HuggingFaceEmbeddings(model_name=self._model_name)
        except Exception as exc:  # noqa: BLE001 - normalize any load failure
            raise ModelLoadError(
                f"Failed to load local embedding model '{self._model_name}': {exc}"
            ) from exc
