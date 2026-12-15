"""Application configuration and environment settings."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR: Path = Path(__file__).resolve().parent
DATA_DIR: Path = BASE_DIR / "data"
CHROMA_DB_DIR: Path = DATA_DIR / "chroma_db"

load_dotenv(dotenv_path=BASE_DIR / ".env", override=False)

# Chunking parameters (required: size 800, overlap 150)
CHUNK_SIZE: int = 800
CHUNK_OVERLAP: int = 150

# RAG parameters (required: top 5 chunks)
TOP_K_CHUNKS: int = 5
DEFAULT_RETRIEVAL_QUERY: str = (
    "key concepts, core definitions, mechanisms, facts, and main ideas"
)
MIN_DOCUMENT_CHARS: int = 150
MIN_CONTEXT_CHARS: int = 150

# Quiz parameters (required: exactly 5 MCQs)
NUM_QUESTIONS: int = 5
MAX_GENERATION_RETRIES: int = 3
MAX_API_RETRIES: int = 3

# Local embedding & vector store settings
EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2").strip()
CHROMA_COLLECTION_NAME: str = os.getenv(
    "CHROMA_COLLECTION_NAME", "rag_quiz_chunks"
).strip()

# Gemini API settings
GEMINI_MODEL: str = "gemini-3.5-flash-lite"


def get_gemini_model() -> str:
    """Return the configured Gemini model, always defaulting to gemini-3.5-flash-lite."""
    load_dotenv(dotenv_path=BASE_DIR / ".env", override=False)
    configured = os.getenv("GEMINI_MODEL", "").strip()
    if configured == GEMINI_MODEL:
        return configured
    return GEMINI_MODEL


def get_gemini_api_key() -> str:
    """Return the configured Gemini API key from environment variables, if set."""
    load_dotenv(dotenv_path=BASE_DIR / ".env", override=False)
    return (
        os.getenv("GEMINI_API_KEY", "").strip()
        or os.getenv("GOOGLE_API_KEY", "").strip()
    )
