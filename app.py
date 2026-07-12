"""
app.py

Streamlit entry point for the AI Research Assistant.

Responsibilities of this file ONLY:
    - Render the UI (uploader, button, progress bar, status messages,
      question box, generated answer, and sources)
    - Orchestrate calls into the `ingestion` and `embeddings` packages
      for building the knowledge base, and into `pipeline.rag_pipeline`
      for question answering
    - Report progress and results back to the user

No PDF parsing, chunking, embedding-PROVIDER-selection, FAISS,
retrieval, prompt-building, or LLM-calling logic lives here - that
belongs in the `ingestion`, `embeddings`, `retrieval`, and `generation`
packages. app.py never calls `retrieval` or `generation` modules
directly for question answering; it only calls
`pipeline.rag_pipeline.answer_question()`, which is the single place
those two stacks are wired together.

NOTE: This milestone adds grounded answer generation (question ->
retrieved chunks -> LLM answer -> citations). It intentionally does
NOT implement conversation memory/chat history, AI agents, web search,
or any study-tool features (flashcards, quizzes, paper comparison) -
those are out of scope until a later milestone.
"""

from __future__ import annotations

import logging
from typing import Optional

import streamlit as st
from dotenv import load_dotenv

from embeddings import EmbeddingProviderError, describe_active_provider, get_embedding_provider
from generation.llm_service import LLMServiceError
from generation.models import GeneratedResponse
from ingestion.chunker import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE, split_pages_into_chunks
from ingestion.pdf_loader import PDFLoadError, extract_pages_from_multiple_pdfs
from ingestion.stats import KnowledgeBaseStats, compute_knowledge_base_stats
from ingestion.vector_store import DEFAULT_INDEX_DIR, build_faiss_index, save_faiss_index
from pipeline.rag_pipeline import answer_question
from retrieval.retriever import DEFAULT_TOP_K, KnowledgeBaseNotFoundError, knowledge_base_exists

# --------------------------------------------------------------------------
# Setup
# --------------------------------------------------------------------------

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

st.set_page_config(page_title="AI Research Assistant - Knowledge Base Builder", page_icon="📚")


# --------------------------------------------------------------------------
# UI helper functions
# --------------------------------------------------------------------------


def render_header() -> None:
    """Render the page title and short description."""
    st.title("📚 AI Research Assistant")
    st.subheader("Knowledge Base Builder")
    st.write(
        "Upload one or more PDF files to build a local FAISS knowledge base, "
        "then ask questions and get grounded, citation-backed answers below."
    )


def render_uploader() -> list:
    """Render the multi-file PDF uploader widget.

    Returns:
        A list of Streamlit UploadedFile objects (possibly empty).
    """
    return st.file_uploader(
        "Upload PDF files",
        type=["pdf"],
        accept_multiple_files=True,
        help="You can select multiple PDF files at once.",
    )


# --------------------------------------------------------------------------
# Core pipeline orchestration
# --------------------------------------------------------------------------


def run_ingestion_pipeline(
    uploaded_files: list, progress_bar, status_placeholder
) -> Optional[KnowledgeBaseStats]:
    """Run the full ingestion pipeline: load -> chunk -> embed -> index -> save.

    Args:
        uploaded_files: List of Streamlit UploadedFile objects.
        progress_bar: A Streamlit progress bar element to update.
        status_placeholder: A Streamlit empty() element used to show
            status text.

    Returns:
        A populated KnowledgeBaseStats instance if the knowledge base
        was built and saved successfully, or None if the pipeline
        failed (errors are shown in the UI).
    """
    try:
        # Step 1: Read PDFs
        status_placeholder.info("📖 Reading PDFs...")
        progress_bar.progress(10)

        files_payload = [(file.name, file.getvalue()) for file in uploaded_files]
        pages = extract_pages_from_multiple_pdfs(files_payload)

        if not pages:
            status_placeholder.error(
                "No readable pages were found in the uploaded PDFs. "
                "The files may be empty, corrupted, or scanned images without text."
            )
            return None

        logger.info("Loaded %d page(s) from %d file(s)", len(pages), len(uploaded_files))
        progress_bar.progress(30)

        # Step 2: Chunk text
        status_placeholder.info("✂️ Chunking text...")
        chunks = split_pages_into_chunks(
            pages,
            chunk_size=DEFAULT_CHUNK_SIZE,
            chunk_overlap=DEFAULT_CHUNK_OVERLAP,
        )

        if not chunks:
            status_placeholder.error("No text chunks could be generated from the uploaded PDFs.")
            return None

        progress_bar.progress(50)

        # Step 3: Create embeddings client
        status_placeholder.info("🧠 Creating embeddings...")
        embeddings_client = get_embedding_provider()
        progress_bar.progress(65)

        # Step 4: Build FAISS index
        status_placeholder.info("🗂️ Building FAISS index...")
        index = build_faiss_index(chunks, embeddings_client)
        progress_bar.progress(85)

        # Step 5: Save FAISS index locally
        status_placeholder.info("💾 Saving knowledge base to disk...")
        save_faiss_index(index, index_dir=DEFAULT_INDEX_DIR)
        progress_bar.progress(100)

        status_placeholder.success(
            f"✅ Knowledge base created successfully! "
            f"Indexed {len(chunks)} chunk(s) from {len(pages)} page(s) "
            f"across {len(uploaded_files)} file(s)."
        )

        # The active provider/model label is read from the embeddings
        # factory (not the client object), since different providers
        # expose their model name under different attribute names.
        # This keeps app.py provider-agnostic.
        embedding_model_name = describe_active_provider()

        return compute_knowledge_base_stats(
            num_files=len(uploaded_files),
            pages=pages,
            chunks=chunks,
            chunk_size=DEFAULT_CHUNK_SIZE,
            chunk_overlap=DEFAULT_CHUNK_OVERLAP,
            embedding_model=embedding_model_name,
            index_dir=DEFAULT_INDEX_DIR,
        )

    except EmbeddingProviderError as exc:
        logger.error("Embedding provider configuration error: %s", exc)
        status_placeholder.error(f"⚠️ Configuration error: {exc}")
        return None
    except PDFLoadError as exc:
        logger.error("PDF load error: %s", exc)
        status_placeholder.error(f"⚠️ Failed to read PDF: {exc}")
        return None
    except ValueError as exc:
        logger.error("Value error during pipeline: %s", exc)
        status_placeholder.error(f"⚠️ {exc}")
        return None
    except Exception as exc:  # noqa: BLE001 - top-level safety net for the UI
        logger.exception("Unexpected error during ingestion pipeline")
        status_placeholder.error(f"❌ An unexpected error occurred: {exc}")
        return None


def render_knowledge_base_summary(stats: KnowledgeBaseStats) -> None:
    """Render the post-build 'Knowledge Base Summary' section.

    Args:
        stats: The KnowledgeBaseStats computed for the most recent
            successful build.
    """
    st.markdown("### 📊 Knowledge Base Summary")

    row_1_col_1, row_1_col_2, row_1_col_3 = st.columns(3)
    row_1_col_1.metric("PDF Files", stats.num_files)
    row_1_col_2.metric("Pages Processed", stats.num_pages)
    row_1_col_3.metric("Text Chunks", stats.num_chunks)

    row_2_col_1, row_2_col_2 = st.columns(2)
    row_2_col_1.metric("Avg. Chunk Length", f"{stats.average_chunk_length:.0f} chars")
    row_2_col_2.metric("Vector Database", stats.vector_db_type)

    with st.expander("⚙️ Build configuration details"):
        st.markdown(
            f"- **Chunk size:** {stats.chunk_size} characters\n"
            f"- **Chunk overlap:** {stats.chunk_overlap} characters\n"
            f"- **Embedding model:** `{stats.embedding_model}`\n"
            f"- **Vector database type:** {stats.vector_db_type}\n"
            f"- **Local storage directory:** `{stats.index_dir}`"
        )


# --------------------------------------------------------------------------
# Question & Answer UI
# --------------------------------------------------------------------------


def render_answer(response: GeneratedResponse) -> None:
    """Render the 'Answer' section.

    Args:
        response: The GeneratedResponse to render.
    """
    st.markdown("#### 🧠 Answer")
    if response.has_sufficient_context:
        st.write(response.answer)
    else:
        st.info(response.answer)


def render_sources(response: GeneratedResponse) -> None:
    """Render the 'Sources' section: one entry per citation.

    Args:
        response: The GeneratedResponse whose citations should be
            rendered. Renders nothing if there are no citations (e.g.
            the insufficient-context case).
    """
    if not response.citations:
        return

    st.markdown("#### 📚 Sources")
    for citation in response.citations:
        st.markdown(
            f"📄 **{citation.source_file}** — Page {citation.page_number} "
            f"(similarity: {citation.similarity_score:.4f})"
        )


def render_qa_section() -> None:
    """Render the question box, Ask button, generated answer, and sources.

    This function contains NO retrieval, prompt-building, or
    LLM-calling logic - it only renders the UI and translates
    exceptions raised by `pipeline.rag_pipeline.answer_question()`
    into user-facing messages. That single function call is the
    entire orchestration this UI depends on.
    """
    st.markdown("### 💬 Ask a Question")
    st.write(
        "Ask a question about the uploaded documents. The answer is generated "
        "using only the retrieved context - never outside knowledge."
    )

    question = st.text_input(
        "Question",
        key="qa_question",
        placeholder="e.g. What methodology does the paper use?",
    )

    ask_clicked = st.button("Ask", type="primary", disabled=not question.strip())

    if not ask_clicked:
        return

    try:
        with st.spinner("Thinking..."):
            response = answer_question(question, k=DEFAULT_TOP_K, index_dir=DEFAULT_INDEX_DIR)
    except ValueError as exc:
        st.warning(str(exc))
        return
    except KnowledgeBaseNotFoundError as exc:
        logger.error("Knowledge base not found: %s", exc)
        st.error(f"⚠️ {exc}")
        return
    except EmbeddingProviderError as exc:
        logger.error("Embedding provider configuration error during Q&A: %s", exc)
        st.error(f"⚠️ Configuration error: {exc}")
        return
    except LLMServiceError as exc:
        logger.error("LLM service error during Q&A: %s", exc)
        st.error(f"⚠️ {exc}")
        return
    except Exception as exc:  # noqa: BLE001 - top-level safety net for the UI
        logger.exception("Unexpected error during question answering")
        st.error(f"❌ An unexpected error occurred: {exc}")
        return

    render_answer(response)
    render_sources(response)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------


def main() -> None:
    """Render the Streamlit app and handle the build + ask flows."""
    render_header()

    uploaded_files = render_uploader()

    build_clicked = st.button("Build Knowledge Base", type="primary", disabled=not uploaded_files)

    if uploaded_files:
        st.caption(f"{len(uploaded_files)} file(s) selected.")

    if build_clicked and uploaded_files:
        progress_bar = st.progress(0)
        status_placeholder = st.empty()
        stats = run_ingestion_pipeline(uploaded_files, progress_bar, status_placeholder)
        if stats is not None:
            # Stored in session_state so the summary survives Streamlit's
            # rerun-on-interaction model (e.g. touching another widget)
            # instead of disappearing until the next build.
            st.session_state["kb_stats"] = stats

    if "kb_stats" in st.session_state:
        render_knowledge_base_summary(st.session_state["kb_stats"])

    # Show the Q&A section once a knowledge base is available - either
    # built earlier in this session, or already present on disk from a
    # previous run of the app.
    if "kb_stats" in st.session_state or knowledge_base_exists(DEFAULT_INDEX_DIR):
        st.divider()
        render_qa_section()


if __name__ == "__main__":
    main()
