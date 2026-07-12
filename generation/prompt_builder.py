"""
prompt_builder.py

Responsible ONLY for constructing the user-facing portion of a RAG
prompt: turning a question and a list of retrieved chunks into a
single, clearly-structured prompt string with separate Context,
Question, and Instructions sections.

This module does NOT call any LLM and does NOT know about Gemini or
any other provider (see llm_service.py for that). It also does NOT
know about the system prompt (see system_prompt.py) - it only builds
the per-turn user content. This separation means prompt construction
can be tested and reused independently of both the system prompt and
whichever LLM backend ultimately receives it.
"""

from __future__ import annotations

import logging
from typing import List

from retrieval.retriever import RetrievedChunk

logger = logging.getLogger(__name__)

_INSTRUCTIONS = (
    "Instructions:\n"
    "- Answer using ONLY the context above.\n"
    "- If the context does not contain enough information, explicitly say so "
    "instead of guessing.\n"
    "- Be concise and technically accurate.\n"
    "- Where relevant, mention which document(s) support your answer."
)

_NO_CONTEXT_PLACEHOLDER = "No relevant context was found in the knowledge base."


def _format_context_block(chunks: List[RetrievedChunk]) -> str:
    """Format retrieved chunks into a single labeled context block.

    Each chunk is tagged with a `[Source N: file, page P]` marker so
    the model can naturally reference its origin when answering.

    Args:
        chunks: Retrieved chunks to include as context, in relevance
            order (most relevant first).

    Returns:
        A single string containing all chunks, each preceded by a
        source marker, separated by blank lines.
    """
    context_sections = []
    for index, chunk in enumerate(chunks, start=1):
        marker = f"[Source {index}: {chunk.source_file}, page {chunk.page_number}]"
        context_sections.append(f"{marker}\n{chunk.text}")
    return "\n\n".join(context_sections)


def build_rag_prompt(question: str, retrieved_documents: List[RetrievedChunk]) -> str:
    """Construct a complete RAG prompt from a question and retrieved chunks.

    Args:
        question: The user's natural language question.
        retrieved_documents: Chunks retrieved for this question, in
            relevance order. May be empty, in which case the context
            section explicitly states that no context was found.

    Returns:
        A complete prompt string with clearly separated Context,
        Question, and Instructions sections, ready to send to an LLM
        alongside the system prompt.

    Raises:
        ValueError: If the question is empty or whitespace only.
    """
    if not question or not question.strip():
        raise ValueError("Question must not be empty.")

    context_block = (
        _format_context_block(retrieved_documents) if retrieved_documents else _NO_CONTEXT_PLACEHOLDER
    )

    prompt = (
        "Context:\n"
        f"{context_block}\n\n"
        "Question:\n"
        f"{question.strip()}\n\n"
        f"{_INSTRUCTIONS}"
    )

    logger.debug(
        "Built RAG prompt (%d chars) from %d chunk(s)", len(prompt), len(retrieved_documents)
    )
    return prompt
