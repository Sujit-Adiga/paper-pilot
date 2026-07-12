"""
rag_pipeline.py

Orchestrates the complete RAG question-answering workflow:

    Question
      -> Retriever            (retrieval.retriever.retrieve_relevant_chunks)
      -> Prompt Builder        (generation.prompt_builder.build_rag_prompt)
      -> LLM Service            (generation.llm_service.generate_answer)
      -> Response Formatter      (generation.response_formatter.format_response)
      -> GeneratedResponse

This is the ONLY module that wires retrieval and generation together.
`app.py` should call `answer_question()` and nothing else from the
retrieval/generation stack directly. Each step below is a single line
delegating to the module that owns that responsibility - this file
contains no retrieval logic, no prompt-formatting logic, and no
LLM-calling logic of its own, which is what makes it trivial to slot
in future features (see the module docstring notes below).

Future extensibility: a multi-turn chat feature could wrap this same
`answer_question()` call with conversation history without touching
retrieval or generation; a flashcard/quiz feature could reuse
`retrieve_relevant_chunks` + a different prompt_builder function and
the same `llm_service.generate_answer`, without duplicating any
retrieval or LLM-calling code.
"""

from __future__ import annotations

import logging

from generation.llm_service import generate_answer, get_model_name
from generation.models import GeneratedResponse
from generation.prompt_builder import build_rag_prompt
from generation.response_formatter import build_insufficient_context_response, format_response
from generation.system_prompt import RESEARCH_ASSISTANT_SYSTEM_PROMPT
from retrieval.retriever import DEFAULT_INDEX_DIR, DEFAULT_TOP_K, retrieve_relevant_chunks

logger = logging.getLogger(__name__)


def answer_question(
    question: str,
    k: int = DEFAULT_TOP_K,
    index_dir: str = DEFAULT_INDEX_DIR,
) -> GeneratedResponse:
    """Answer a question using Retrieval-Augmented Generation.

    Retrieves the top-k most relevant chunks for the question, builds a
    grounded prompt from them, calls the configured LLM, and formats
    the result. If no relevant chunks are found, the LLM is never
    called and a standard "insufficient information" response is
    returned instead - this keeps the retriever and the LLM cleanly
    separated: the retriever only ever returns chunks (or none), and
    only this orchestration function decides what to do with that
    result.

    Args:
        question: The user's natural language question.
        k: Number of top chunks to retrieve as context.
        index_dir: Directory where the FAISS index is stored.

    Returns:
        A GeneratedResponse containing the answer, citations, the
        model used, and the raw retrieved chunks.

    Raises:
        ValueError: If the question is empty or whitespace only
            (propagated from `retrieval.retrieve_relevant_chunks`).
        KnowledgeBaseNotFoundError: If no knowledge base exists yet
            (propagated from `retrieval.retriever`).
        EmbeddingProviderError: If the active embedding provider is
            misconfigured (propagated from `embeddings`, via
            `retrieval.retriever`).
        LLMServiceError: If the LLM call fails (propagated from
            `generation.llm_service`).
    """
    logger.info("Answering question via RAG pipeline: %r", question)

    retrieved_documents = retrieve_relevant_chunks(question, k=k, index_dir=index_dir)

    if not retrieved_documents:
        logger.info("No relevant chunks found for question; skipping LLM call.")
        return build_insufficient_context_response(retrieved_documents)

    user_prompt = build_rag_prompt(question, retrieved_documents)
    raw_answer = generate_answer(RESEARCH_ASSISTANT_SYSTEM_PROMPT, user_prompt)

    return format_response(
        raw_answer=raw_answer,
        retrieved_documents=retrieved_documents,
        model=get_model_name(),
    )
