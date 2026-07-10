"""
pdf_loader.py

Responsible for reading PDF files and extracting raw text content
from every page using PyMuPDF (fitz).

This module has a single responsibility: turn PDF bytes/paths into
plain text, tagged with source metadata (file name, page number).
It does not know anything about chunking, embeddings, or vector
stores.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import List, Union

import fitz  # PyMuPDF

logger = logging.getLogger(__name__)


@dataclass
class PageDocument:
    """Represents the extracted text of a single PDF page.

    Attributes:
        source_file: Original file name the page came from.
        page_number: 1-indexed page number within the source file.
        text: Extracted plain text content of the page.
    """

    source_file: str
    page_number: int
    text: str


class PDFLoadError(Exception):
    """Raised when a PDF file cannot be opened or read."""


def _open_pdf(file_path_or_bytes: Union[str, Path, bytes], file_name: str) -> fitz.Document:
    """Open a PDF document from a path or raw bytes.

    Args:
        file_path_or_bytes: A filesystem path (str/Path) or raw PDF bytes
            (e.g. from a Streamlit UploadedFile).
        file_name: Human-readable name of the file, used for logging
            and error messages.

    Returns:
        An opened fitz.Document instance.

    Raises:
        PDFLoadError: If the file cannot be opened as a valid PDF.
    """
    try:
        if isinstance(file_path_or_bytes, (str, Path)):
            return fitz.open(str(file_path_or_bytes))
        return fitz.open(stream=file_path_or_bytes, filetype="pdf")
    except Exception as exc:  # noqa: BLE001 - we re-raise as a domain error
        raise PDFLoadError(f"Could not open '{file_name}' as a PDF: {exc}") from exc


def extract_pages_from_pdf(
    file_path_or_bytes: Union[str, Path, bytes],
    file_name: str,
) -> List[PageDocument]:
    """Extract text from every page of a single PDF.

    Args:
        file_path_or_bytes: A filesystem path (str/Path) or raw PDF bytes.
        file_name: Human-readable name of the file (used for metadata
            and error messages).

    Returns:
        A list of PageDocument objects, one per page. Pages with no
        extractable text are still included with an empty string, so
        page numbering stays consistent with the source PDF.

    Raises:
        PDFLoadError: If the PDF cannot be opened or read.
    """
    logger.info("Opening PDF: %s", file_name)
    document = _open_pdf(file_path_or_bytes, file_name)

    pages: List[PageDocument] = []
    try:
        for page_index in range(document.page_count):
            page = document.load_page(page_index)
            text = page.get_text("text") or ""
            pages.append(
                PageDocument(
                    source_file=file_name,
                    page_number=page_index + 1,
                    text=text.strip(),
                )
            )
        logger.info("Extracted %d page(s) from %s", len(pages), file_name)
    except Exception as exc:  # noqa: BLE001
        raise PDFLoadError(f"Failed while reading pages from '{file_name}': {exc}") from exc
    finally:
        document.close()

    return pages


def extract_pages_from_multiple_pdfs(
    files: List[tuple[str, Union[str, Path, bytes]]],
) -> List[PageDocument]:
    """Extract text from multiple PDFs.

    Args:
        files: A list of (file_name, file_path_or_bytes) tuples.

    Returns:
        A combined list of PageDocument objects from all successfully
        processed files. Files that fail to load are skipped (and
        logged) rather than aborting the whole batch.
    """
    all_pages: List[PageDocument] = []

    for file_name, file_path_or_bytes in files:
        try:
            pages = extract_pages_from_pdf(file_path_or_bytes, file_name)
            all_pages.extend(pages)
        except PDFLoadError as exc:
            logger.error("Skipping file '%s' due to error: %s", file_name, exc)

    return all_pages
