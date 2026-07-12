"""
response_formatter.py

Responsible ONLY for turning a raw LLM answer plus the chunks used as
context into a structured GeneratedResponse: extracting and
de-duplicating citations (source file, page number, similarity score)
and packaging everything the UI needs to render.

This module has NO LLM logic and performs NO retrieval - it is a pure
data-shaping layer between llm_service's raw text and the UI. It also
owns the standard "insufficient context" response, since deciding how
to *format* the no-context case is the same responsibility as
formatting any other response.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

from generation.models import Citation, GeneratedResponse
from retrieval.retriever import RetrievedChunk

logger = logging.getLogger(__name__)

INSUFFICIENT_CONTEXT_MESSAGE = "I couldn't find sufficient information in the uploaded documents."


def _build_citations(retrieved_documents: List[RetrievedChunk]) -> List[Citation]:
    """Build a de-duplicated, ranked list of citations from retrieved chunks.

    Multiple chunks from the same (source_file, page_number) pair are
    collapsed into a single citation, keeping the highest similarity
    score seen for that page. Citations are ordered by first
    appearance, which matches retrieval relevance order.

    Args:
        retrieved_documents: Chunks used as context for the answer.

    Returns:
        A list of Citation objects, one per unique (file, page) pair.
    """
    citations_by_key: Dict[Tuple[str, int], Citation] = {}
    for chunk in retrieved_documents:
        key = (chunk.source_file, chunk.page_number)
        existing = citations_by_key.get(key)
        if existing is None or chunk.similarity_score > existing.similarity_score:
            citations_by_key[key] = Citation(
                source_file=chunk.source_file,
                page_number=chunk.page_number,
                similarity_score=chunk.similarity_score,
            )
    return list(citations_by_key.values())


def format_response(
    raw_answer: str,
    retrieved_documents: List[RetrievedChunk],
    model: str,
) -> GeneratedResponse:
    """Format a raw LLM answer and its supporting chunks into a GeneratedResponse.

    Args:
        raw_answer: The raw text returned by the LLM.
        retrieved_documents: The chunks used as context for this answer.
        model: Identifier of the LLM that generated the answer.

    Returns:
        A populated GeneratedResponse with de-duplicated citations.
    """
    citations = _build_citations(retrieved_documents)
    logger.info("Formatted response with %d citation(s)", len(citations))
    return GeneratedResponse(
        answer=raw_answer.strip(),
        citations=citations,
        model=model,
        retrieved_documents=retrieved_documents,
        has_sufficient_context=True,
    )


def build_insufficient_context_response(
    retrieved_documents: Optional[List[RetrievedChunk]] = None,
) -> GeneratedResponse:
    """Build the standard 'not enough information' response.

    Used when retrieval returns no relevant chunks at all, so the LLM
    is never called - avoiding unnecessary cost/latency and guaranteeing
    consistent copy for this case.

    Args:
        retrieved_documents: Any chunks that were retrieved (normally
            empty in this scenario, but accepted for completeness/future
            reuse).

    Returns:
        A GeneratedResponse with the standard insufficient-context
        message, no citations, and `has_sufficient_context=False`.
    """
    return GeneratedResponse(
        answer=INSUFFICIENT_CONTEXT_MESSAGE,
        citations=[],
        model="n/a",
        retrieved_documents=retrieved_documents or [],
        has_sufficient_context=False,
    )
