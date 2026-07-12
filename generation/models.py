"""
models.py

Dataclasses shared across the generation package and the RAG pipeline.

This is the single home for the data shapes that flow out of
response_formatter.py and into the Streamlit UI. Centralizing them
here means prompt_builder.py, llm_service.py, response_formatter.py,
and pipeline/rag_pipeline.py all agree on one definition instead of
each inventing their own - and any future feature (flashcards, quizzes,
paper comparison) that needs to reuse "a generated response with
citations" can import these types instead of redefining them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

from retrieval.retriever import RetrievedChunk


@dataclass
class Citation:
    """A single citation shown alongside a generated answer.

    Attributes:
        source_file: Name of the PDF the cited content came from.
        page_number: 1-indexed page number the cited content came from.
        similarity_score: Similarity score in (0, 1] for the cited chunk,
            where values closer to 1.0 indicate a closer semantic match.
    """

    source_file: str
    page_number: int
    similarity_score: float


@dataclass
class GeneratedResponse:
    """The complete result of a single RAG question-answering turn.

    Attributes:
        answer: The generated answer text.
        citations: De-duplicated, ranked list of Citation objects
            supporting the answer.
        model: Identifier of the LLM used to generate the answer
            (e.g. "gemini-2.5-flash"), or "n/a" if no LLM call was made.
        retrieved_documents: The raw RetrievedChunk objects used as
            context, preserved for debugging, inspection, or reuse by
            future features (e.g. showing full chunk text on demand).
        has_sufficient_context: False when no relevant chunks were
            found at all, meaning `answer` is the standard
            "insufficient information" message rather than a
            model-generated, grounded answer.
    """

    answer: str
    citations: List[Citation]
    model: str
    retrieved_documents: List[RetrievedChunk] = field(default_factory=list)
    has_sufficient_context: bool = True
