"""PDF extraction and text chunking service using PyMuPDF and LangChain."""

from __future__ import annotations

import hashlib
import re

import pymupdf
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import CHUNK_OVERLAP, CHUNK_SIZE, MIN_DOCUMENT_CHARS
from models.quiz_models import DocumentChunk


class PDFProcessingError(Exception):
    """Raised when an uploaded PDF cannot be read or contains no usable text."""


class InsufficientDocumentError(PDFProcessingError):
    """Raised when extracted PDF text is too short for generating a quiz."""


def compute_document_id(file_bytes: bytes, file_name: str) -> str:
    """Create a deterministic identifier from file content hash and filename."""
    digest = hashlib.sha256(file_bytes).hexdigest()[:12]
    stem = re.sub(r"[^a-zA-Z0-9_-]+", "_", file_name.rsplit(".", 1)[0]).strip("_")
    slug = (stem[:32] or "document").lower()
    return f"{slug}_{digest}"


def _clean_page_text(raw_text: str) -> str:
    lines = [line.strip() for line in raw_text.splitlines()]
    collapsed = "\n".join(line for line in lines if line)
    return re.sub(r"\n{3,}", "\n\n", collapsed).strip()


def extract_and_chunk_pdf(
    file_bytes: bytes,
    file_name: str,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> tuple[str, list[DocumentChunk], dict[str, int]]:
    """Extract text per page from PDF bytes and split into overlapping chunks."""
    if not file_bytes:
        raise PDFProcessingError("The uploaded file is empty (0 bytes).")

    if b"%PDF" not in file_bytes[:1024]:
        raise PDFProcessingError(
            "Invalid file format. Please upload a valid PDF document."
        )

    try:
        doc = pymupdf.open(stream=file_bytes, filetype="pdf")
    except Exception as exc:
        raise PDFProcessingError(
            "Failed to open the PDF. The file may be corrupted or malformed."
        ) from exc

    page_texts: list[tuple[int, str]] = []
    try:
        if doc.needs_pass:
            raise PDFProcessingError(
                "Password-protected PDFs are not supported. Please unlock the PDF first."
            )

        page_count = len(doc)
        if page_count == 0:
            raise PDFProcessingError("The uploaded PDF contains zero pages.")

        for page_idx in range(page_count):
            raw_text = doc[page_idx].get_text("text") or ""
            cleaned = _clean_page_text(raw_text)
            if cleaned:
                page_texts.append((page_idx + 1, cleaned))
    finally:
        doc.close()

    if not page_texts:
        raise PDFProcessingError(
            "No extractable text found in this PDF. It may be blank or scanned/image-only."
        )

    total_chars = sum(len(text) for _, text in page_texts)
    if total_chars < MIN_DOCUMENT_CHARS:
        raise InsufficientDocumentError(
            "The uploaded PDF contains too little text to generate a 5-question quiz."
        )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    document_id = compute_document_id(file_bytes, file_name)
    chunks: list[DocumentChunk] = []
    global_chunk_index = 0

    for page_number, text in page_texts:
        splits = splitter.split_text(text)
        for split in splits:
            cleaned_split = split.strip()
            if not cleaned_split:
                continue
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{document_id}_p{page_number}_c{global_chunk_index}",
                    text=cleaned_split,
                    document_id=document_id,
                    document_name=file_name,
                    page_number=page_number,
                    chunk_index=global_chunk_index,
                )
            )
            global_chunk_index += 1

    if not chunks:
        raise PDFProcessingError("Unable to create text chunks from the uploaded PDF.")

    stats = {
        "page_count": page_count,
        "non_empty_pages": len(page_texts),
        "chunk_count": len(chunks),
        "total_chars": total_chars,
    }
    return document_id, chunks, stats
