"""
gemini_provider.py

Embedding provider backed by Google's Gemini embedding models, via
langchain-google-genai's GoogleGenerativeAIEmbeddings.

Requires network access and a valid GOOGLE_API_KEY at build time (and
at embedding time, since every embed call hits the Gemini API).
"""

from __future__ import annotations

import logging
import os

from langchain_core.embeddings import Embeddings
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from embeddings.base import BaseEmbeddingProvider, EmbeddingProviderError

logger = logging.getLogger(__name__)

DEFAULT_GEMINI_MODEL = "models/gemini-embedding-001"


class MissingAPIKeyError(EmbeddingProviderError):
    """Raised when the Google API key is not configured."""


class GeminiEmbeddingProvider(BaseEmbeddingProvider):
    """Embedding provider that wraps Google's Gemini embedding models.

    Attributes:
        provider_name: Registry key for this provider ("gemini").
    """

    provider_name = "gemini"

    def __init__(self, model_name: str = DEFAULT_GEMINI_MODEL) -> None:
        """Configure (but do not yet build) the Gemini embeddings provider.

        Args:
            model_name: The Google embedding model identifier to use.
        """
        self._model_name = model_name

    @property
    def model_name(self) -> str:
        """Return the configured Gemini model identifier."""
        return self._model_name

    def build(self) -> Embeddings:
        """Construct a configured GoogleGenerativeAIEmbeddings client.

        Reads the API key from the GOOGLE_API_KEY environment variable
        (expected to be loaded from a .env file via python-dotenv at
        application startup).

        Returns:
            A configured GoogleGenerativeAIEmbeddings instance (satisfies
            the LangChain `Embeddings` interface).

        Raises:
            MissingAPIKeyError: If GOOGLE_API_KEY is not set in the
                environment.
        """
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise MissingAPIKeyError(
                "GOOGLE_API_KEY is not set. Add it to your .env file "
                "(see .env.example) before using EMBEDDING_PROVIDER=gemini."
            )

        logger.info("Initializing Gemini embeddings model: %s", self._model_name)
        return GoogleGenerativeAIEmbeddings(model=self._model_name, google_api_key=api_key)
