"""Generate a structured paper summary from paper-specific retrieval context."""

from __future__ import annotations

import logging
from typing import List

from generation.llm_service import generate_answer
from retrieval.retriever import RetrievedChunk, retrieve_document_chunks
from generation.system_prompt import RESEARCH_ASSISTANT_SYSTEM_PROMPT

logger = logging.getLogger(__name__)

DEFAULT_SUMMARY_CHUNK_COUNT = 15


def _build_summary_prompt(source_file: str, chunks: List[RetrievedChunk]) -> str:
    """Construct a prompt that asks the LLM to summarize the selected paper."""
    context_sections = [
        f"Chunk {index}: {chunk.text.strip()}"
        for index, chunk in enumerate(chunks, start=1)
        if chunk.text and chunk.text.strip()
    ]

    context_block = "\n\n".join(context_sections) if context_sections else "No context was retrieved."

    return f"""You are summarizing the paper '{source_file}'.

Only use the supplied context below to write the summary.
If information is unavailable, say so explicitly.
Do not hallucinate or invent details.

Write the summary in Markdown with the following sections:

# Overview

# Problem Statement

# Methodology

# Key Contributions

# Results

# Limitations

# Future Work

Supplied context:
{context_block}
"""


def generate_summary(source_file: str) -> str:
    """Generate a structured Markdown summary for a single paper.

    Args:
        source_file: The source filename of the paper to summarize.

    Returns:
        A Markdown-formatted summary based only on the retrieved context.

    Raises:
        ValueError: If the supplied source_file is empty.
        KnowledgeBaseNotFoundError: If no knowledge base exists.
        LLMServiceError: If the LLM cannot generate a response.
    """
    if not source_file or not source_file.strip():
        raise ValueError("source_file must not be empty.")

    normalized_source_file = source_file.strip()
    logger.info(
        "Generating paper summary for '%s' using up to %d chunks",
        normalized_source_file,
        DEFAULT_SUMMARY_CHUNK_COUNT,
    )

    chunks = retrieve_document_chunks(
        query="Summarize this paper",
        source_file=normalized_source_file,
        k=DEFAULT_SUMMARY_CHUNK_COUNT,
    )

    if not chunks:
        logger.warning("No chunks were retrieved for '%s'", normalized_source_file)

    prompt = _build_summary_prompt(normalized_source_file, chunks)
    return generate_answer(RESEARCH_ASSISTANT_SYSTEM_PROMPT, prompt)
