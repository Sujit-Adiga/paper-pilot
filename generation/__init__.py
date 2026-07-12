"""
Generation package.

Implements grounded Retrieval-Augmented answer generation on top of
the existing `retrieval` package. Each module here has exactly ONE
responsibility, and none of them call each other's concerns:

    models.py             -> Citation / GeneratedResponse dataclasses
    system_prompt.py       -> reusable system prompt text (data only)
    prompt_builder.py      -> question + chunks -> prompt string (NEVER calls an LLM)
    llm_service.py          -> prompt string -> raw LLM text (NEVER retrieves, NEVER builds prompts)
    response_formatter.py   -> raw LLM text + chunks -> GeneratedResponse (NO LLM logic)

`pipeline.rag_pipeline.answer_question()` is the only place these are
wired together. Nothing in this package performs retrieval directly -
it always receives already-retrieved `RetrievedChunk` objects from the
`retrieval` package.
"""

from generation.llm_service import (
    DEFAULT_GEMINI_CHAT_MODEL,
    LLMServiceError,
    MissingAPIKeyError,
    generate_answer,
    get_model_name,
)
from generation.models import Citation, GeneratedResponse
from generation.prompt_builder import build_rag_prompt
from generation.response_formatter import (
    INSUFFICIENT_CONTEXT_MESSAGE,
    build_insufficient_context_response,
    format_response,
)
from generation.system_prompt import RESEARCH_ASSISTANT_SYSTEM_PROMPT

__all__ = [
    "Citation",
    "GeneratedResponse",
    "RESEARCH_ASSISTANT_SYSTEM_PROMPT",
    "build_rag_prompt",
    "generate_answer",
    "get_model_name",
    "DEFAULT_GEMINI_CHAT_MODEL",
    "LLMServiceError",
    "MissingAPIKeyError",
    "format_response",
    "build_insufficient_context_response",
    "INSUFFICIENT_CONTEXT_MESSAGE",
]
