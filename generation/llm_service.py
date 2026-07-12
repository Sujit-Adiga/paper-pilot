"""
llm_service.py

Responsible ONLY for calling the configured chat LLM with an already-
built (system_prompt, user_prompt) pair and returning its raw text
response.

This module does NOT construct prompts (see prompt_builder.py) and
does NOT perform retrieval (see retrieval/retriever.py). It has no
knowledge of chunks, citations, or how the prompt was assembled - it
only knows how to send text to an LLM and hand back text.

The chat model identifier is read from the GEMINI_MODEL environment
variable (defaulting to Gemini 2.5 Flash), so switching models never
requires a code change here.
"""

from __future__ import annotations

import logging
import os

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI

logger = logging.getLogger(__name__)

DEFAULT_GEMINI_CHAT_MODEL = "gemini-2.5-flash"
DEFAULT_TEMPERATURE = 0.0


class LLMServiceError(Exception):
    """Raised when the LLM cannot be configured or invoked."""


class MissingAPIKeyError(LLMServiceError):
    """Raised when GOOGLE_API_KEY is not configured for LLM calls."""


def get_model_name() -> str:
    """Resolve the configured chat model name.

    Returns:
        The model identifier from the GEMINI_MODEL environment
        variable, or DEFAULT_GEMINI_CHAT_MODEL if unset.
    """
    return os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_CHAT_MODEL).strip()


def generate_answer(system_prompt: str, user_prompt: str) -> str:
    """Call the configured LLM and return its raw text response.

    Args:
        system_prompt: The system-level instruction/persona text
            (typically `system_prompt.RESEARCH_ASSISTANT_SYSTEM_PROMPT`).
        user_prompt: The complete user-facing prompt (context, question,
            instructions), typically built by
            `prompt_builder.build_rag_prompt`.

    Returns:
        The raw text of the LLM's response.

    Raises:
        MissingAPIKeyError: If GOOGLE_API_KEY is not set.
        LLMServiceError: If the LLM call fails for any other reason,
            or returns an empty/unexpected response.
    """
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise MissingAPIKeyError(
            "GOOGLE_API_KEY is not set. Add it to your .env file before asking a question."
        )

    model_name = get_model_name()
    logger.info("Calling Gemini chat model: %s", model_name)

    try:
        chat_model = ChatGoogleGenerativeAI(
            model=model_name,
            google_api_key=api_key,
            temperature=DEFAULT_TEMPERATURE,
        )
        messages = [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
        response = chat_model.invoke(messages)
    except LLMServiceError:
        raise
    except Exception as exc:  # noqa: BLE001 - normalize any provider failure
        logger.exception("LLM call failed")
        raise LLMServiceError(f"Failed to generate an answer: {exc}") from exc

    raw_text = getattr(response, "content", None)
    if not raw_text or not isinstance(raw_text, str):
        raise LLMServiceError("The LLM returned an empty or unexpected response.")

    logger.info("Received LLM response (%d chars)", len(raw_text))
    return raw_text
