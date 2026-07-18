"""Generate a structured comparison between two research papers."""

from __future__ import annotations

import logging
from typing import List

from generation.llm_service import generate_answer
from generation.system_prompt import RESEARCH_ASSISTANT_SYSTEM_PROMPT
from retrieval.retriever import RetrievedChunk, retrieve_document_chunks

logger = logging.getLogger(__name__)

DEFAULT_COMPARISON_CHUNK_COUNT = 15


def _build_comparison_prompt(
    source_file_1: str,
    source_file_2: str,
    paper_1_chunks: List[RetrievedChunk],
    paper_2_chunks: List[RetrievedChunk],
) -> str:
    """Construct a prompt asking the LLM to compare two papers."""
    paper_1_context = _format_context("Paper 1", paper_1_chunks)
    paper_2_context = _format_context("Paper 2", paper_2_chunks)

    return f"""You are comparing two papers: '{source_file_1}' and '{source_file_2}'.

Compare them only using the supplied context below.
Never hallucinate or invent details.
If information is unavailable for a section, say so explicitly.

Write the comparison in Markdown with the following sections:

# Research Problem

# Motivation

# Methodology

# Model / Algorithm

# Dataset

# Experimental Results

# Advantages

# Limitations

# Future Work

# Overall Differences

Paper 1 context:
{paper_1_context}

Paper 2 context:
{paper_2_context}
"""


def _format_context(label: str, chunks: List[RetrievedChunk]) -> str:
    """Render retrieved chunks as a readable context block."""
    context_sections = [
        f"Chunk {index}: {chunk.text.strip()}"
        for index, chunk in enumerate(chunks, start=1)
        if chunk.text and chunk.text.strip()
    ]
    return "\n\n".join(context_sections) if context_sections else "No context was retrieved."


def compare_papers(source_file_1: str, source_file_2: str) -> str:
    """Generate a structured Markdown comparison for two indexed papers.

    Args:
        source_file_1: Source filename for the first paper.
        source_file_2: Source filename for the second paper.

    Returns:
        A Markdown-formatted comparison based only on the retrieved context.

    Raises:
        ValueError: If either source file is empty.
        KnowledgeBaseNotFoundError: If no knowledge base exists.
        LLMServiceError: If the LLM cannot generate a response.
    """
    if not source_file_1 or not source_file_1.strip():
        raise ValueError("source_file_1 must not be empty.")
    if not source_file_2 or not source_file_2.strip():
        raise ValueError("source_file_2 must not be empty.")

    normalized_source_file_1 = source_file_1.strip()
    normalized_source_file_2 = source_file_2.strip()

    logger.info(
        "Comparing papers '%s' and '%s' using up to %d chunks each",
        normalized_source_file_1,
        normalized_source_file_2,
        DEFAULT_COMPARISON_CHUNK_COUNT,
    )

    paper_1_chunks = retrieve_document_chunks(
        query="Compare this paper with another paper",
        source_file=normalized_source_file_1,
        k=DEFAULT_COMPARISON_CHUNK_COUNT,
    )
    paper_2_chunks = retrieve_document_chunks(
        query="Compare this paper with another paper",
        source_file=normalized_source_file_2,
        k=DEFAULT_COMPARISON_CHUNK_COUNT,
    )

    prompt = _build_comparison_prompt(
        normalized_source_file_1,
        normalized_source_file_2,
        paper_1_chunks,
        paper_2_chunks,
    )
    return generate_answer(RESEARCH_ASSISTANT_SYSTEM_PROMPT, prompt)
