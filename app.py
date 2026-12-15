"""Streamlit entry point for the RAG-Based MCQ Quiz Generator."""

from __future__ import annotations

import hashlib
import html
import uuid
from typing import Optional

import streamlit as st

from config import TOP_K_CHUNKS
from models.quiz_models import OptionKey
from services.embedding_service import EmbeddingService
from services.evaluation_service import evaluate_quiz
from services.pdf_processor import PDFProcessingError, extract_and_chunk_pdf
from services.quiz_generator import (
    InsufficientContextError,
    LLMUnavailableError,
    QuizGenerationError,
    QuizGeneratorService,
    to_public_questions,
)
from services.retrieval_service import RetrievalService
from services.vector_store import VectorStoreService

st.set_page_config(
    page_title="RAG MCQ Quiz Generator",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _clean_html(markup: str) -> str:
    """Strip leading indentation/blank lines so CommonMark never renders HTML as code."""
    return "\n".join(line.strip() for line in markup.splitlines() if line.strip())


CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
}

.stApp {
    background:
        radial-gradient(ellipse 80% 45% at 55% -10%, rgba(108, 71, 255, 0.34) 0%, rgba(36, 48, 120, 0.22) 45%, transparent 75%),
        linear-gradient(180deg, #0b1024 0%, #090d1b 100%);
    color: #eef2ff;
}

[data-testid="stHeader"] {
    background: transparent !important;
}

.block-container {
    padding-top: 1.15rem !important;
    padding-bottom: 2rem !important;
    max-width: 1320px;
}

/* Sidebar styling */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0e1329 0%, #090c1a 100%) !important;
    border-right: 1px solid rgba(139, 92, 246, 0.2) !important;
}

[data-testid="stSidebar"] > div:first-child {
    padding-top: 1rem;
}

.sidebar-brand {
    text-align: center;
    padding: 0.45rem 0.6rem 1.05rem 0.6rem;
    border-bottom: 1px solid rgba(148, 163, 184, 0.14);
    margin-bottom: 1.05rem;
}

.sidebar-brand-title {
    font-size: 1.28rem;
    font-weight: 800;
    line-height: 1.25;
    color: #f8fafc;
    margin-top: 0.45rem;
    letter-spacing: -0.02em;
}

.sidebar-brand-sub {
    font-size: 0.79rem;
    color: #94a3b8;
    margin-top: 0.4rem;
    line-height: 1.45;
}

.stepper-wrap {
    position: relative;
    padding-left: 0.25rem;
    margin-top: 0.4rem;
}

.step-row {
    display: flex;
    align-items: flex-start;
    gap: 0.8rem;
    position: relative;
    padding-bottom: 1rem;
}

.step-row:not(:last-child)::after {
    content: "";
    position: absolute;
    left: 14px;
    top: 30px;
    bottom: 0;
    width: 2px;
    background: rgba(148, 163, 184, 0.22);
}

.step-row.step-done:not(:last-child)::after {
    background: linear-gradient(180deg, #6c47ff, #38bdf8);
}

.step-circle {
    width: 30px;
    height: 30px;
    border-radius: 999px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 0.78rem;
    font-weight: 700;
    flex-shrink: 0;
    z-index: 1;
    border: 1px solid rgba(148, 163, 184, 0.28);
    background: #171e3a;
    color: #94a3b8;
}

.step-active .step-circle {
    background: linear-gradient(135deg, #7c5cff, #4f7cff);
    color: #ffffff;
    border-color: rgba(196, 181, 253, 0.65);
    box-shadow: 0 0 14px rgba(124, 92, 255, 0.65);
}

.step-done .step-circle {
    background: rgba(16, 185, 129, 0.22);
    color: #34d399;
    border-color: rgba(52, 211, 153, 0.55);
}

.step-title {
    font-size: 0.88rem;
    font-weight: 600;
    color: #cbd5e1;
    line-height: 1.25;
}

.step-active .step-title {
    color: #ffffff;
}

.step-done .step-title {
    color: #e2e8f0;
}

.step-sub {
    font-size: 0.74rem;
    color: #64748b;
    margin-top: 0.12rem;
}

.sidebar-books {
    margin-top: 1.5rem;
    text-align: center;
    opacity: 0.92;
}

/* Header banner */
.hero-banner {
    background: linear-gradient(95deg, rgba(108, 71, 255, 0.45) 0%, rgba(59, 64, 158, 0.38) 52%, rgba(20, 26, 54, 0.92) 100%);
    border: 1px solid rgba(139, 92, 246, 0.35);
    border-radius: 16px;
    padding: 1rem 1.4rem;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 1rem;
    margin-bottom: 1rem;
    box-shadow: 0 10px 30px rgba(8, 11, 26, 0.45);
}

.hero-left {
    display: flex;
    align-items: center;
    gap: 0.95rem;
}

.hero-title {
    font-size: 1.7rem;
    font-weight: 800;
    color: #ffffff;
    letter-spacing: -0.025em;
    line-height: 1.15;
    margin: 0;
}

.hero-subtitle {
    font-size: 0.92rem;
    color: #cbd5e1;
    margin-top: 0.2rem;
}

.gemini-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.48rem;
    background: rgba(15, 23, 42, 0.78);
    border: 1px solid rgba(148, 163, 184, 0.28);
    border-radius: 999px;
    padding: 0.42rem 0.95rem;
    font-size: 0.84rem;
    font-weight: 600;
    color: #e2e8f0;
    white-space: nowrap;
}

/* Native bordered containers styled as dark SaaS cards */
[data-testid="stVerticalBlockBorderWrapper"] {
    background: rgba(18, 24, 49, 0.88) !important;
    border: 1px solid rgba(139, 92, 246, 0.22) !important;
    border-radius: 14px !important;
    padding: 0.35rem 0.5rem !important;
}

/* File uploader card styling */
[data-testid="stFileUploader"] label {
    color: #f1f5f9 !important;
    font-weight: 700 !important;
    font-size: 1rem !important;
}

[data-testid="stFileUploaderDropzone"] {
    background: linear-gradient(180deg, rgba(22, 29, 60, 0.92), rgba(16, 21, 44, 0.95)) !important;
    border: 1.5px dashed rgba(124, 92, 255, 0.55) !important;
    border-radius: 14px !important;
    padding: 1.35rem 1.25rem !important;
    color: #e2e8f0 !important;
    transition: border-color 0.2s ease, background 0.2s ease;
}

[data-testid="stFileUploaderDropzone"]:hover {
    border-color: #8b5cf6 !important;
    background: rgba(29, 37, 74, 0.95) !important;
}

[data-testid="stFileUploaderDropzoneInstructions"] div,
[data-testid="stFileUploaderDropzoneInstructions"] span,
[data-testid="stFileUploaderDropzoneInstructions"] small {
    color: #cbd5e1 !important;
}

[data-testid="stFileUploaderDropzone"] svg {
    fill: #7c5cff !important;
    color: #7c5cff !important;
}

[data-testid="stFileUploaderDropzone"] button {
    background: linear-gradient(90deg, #6c47ff 0%, #5661ff 100%) !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 9px !important;
    font-weight: 600 !important;
    padding: 0.45rem 1.05rem !important;
}

[data-testid="stFileUploaderFileName"] {
    color: #e2e8f0 !important;
}

/* How It Works card */
.how-card {
    background: rgba(18, 24, 49, 0.92);
    border: 1px solid rgba(148, 163, 184, 0.18);
    border-radius: 14px;
    padding: 1rem 1.15rem;
}

.how-title {
    font-size: 1rem;
    font-weight: 700;
    color: #f8fafc;
    margin-bottom: 0.8rem;
    display: flex;
    align-items: center;
    gap: 0.5rem;
}

.how-item {
    display: flex;
    align-items: center;
    gap: 0.65rem;
    font-size: 0.84rem;
    color: #cbd5e1;
    margin-bottom: 0.64rem;
    line-height: 1.35;
}

.how-item:last-child {
    margin-bottom: 0;
}

.how-num {
    width: 22px;
    height: 22px;
    border-radius: 999px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    font-size: 0.74rem;
    font-weight: 700;
    color: #ffffff;
    flex-shrink: 0;
}

/* Status banner */
.status-banner {
    border-radius: 12px;
    padding: 0.82rem 1.15rem;
    display: flex;
    align-items: center;
    gap: 0.85rem;
    margin: 0.6rem 0 0.8rem 0;
}

.status-idle {
    background: rgba(30, 41, 59, 0.55);
    border: 1px solid rgba(148, 163, 184, 0.25);
    color: #cbd5e1;
}

.status-uploading {
    background: rgba(245, 158, 11, 0.14);
    border: 1px solid rgba(245, 158, 11, 0.45);
    color: #fde68a;
}

.status-processing {
    background: rgba(59, 130, 246, 0.15);
    border: 1px solid rgba(96, 165, 250, 0.45);
    color: #bfdbfe;
}

.status-ready {
    background: linear-gradient(90deg, rgba(16, 185, 129, 0.18), rgba(6, 95, 70, 0.22));
    border: 1px solid rgba(16, 185, 129, 0.5);
    color: #d1fae5;
}

.status-error {
    background: rgba(239, 68, 68, 0.15);
    border: 1px solid rgba(248, 113, 113, 0.5);
    color: #fecaca;
}

.status-icon {
    width: 30px;
    height: 30px;
    border-radius: 999px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    font-weight: 700;
    font-size: 0.95rem;
    flex-shrink: 0;
}

.status-ready .status-icon { background: #10b981; color: #052e16; }
.status-uploading .status-icon { background: #f59e0b; color: #451a03; }
.status-processing .status-icon { background: #3b82f6; color: #eff6ff; }
.status-error .status-icon { background: #ef4444; color: #ffffff; }
.status-idle .status-icon { background: #334155; color: #cbd5e1; }

.status-heading {
    font-weight: 700;
    font-size: 0.96rem;
    line-height: 1.25;
}

.status-sub {
    font-size: 0.83rem;
    opacity: 0.9;
    margin-top: 0.15rem;
}

/* Text input styling */
[data-testid="stTextInput"] input {
    background: rgba(15, 21, 44, 0.9) !important;
    border: 1px solid rgba(139, 92, 246, 0.3) !important;
    border-radius: 10px !important;
    color: #f8fafc !important;
}

[data-testid="stTextInput"] label {
    color: #cbd5e1 !important;
    font-size: 0.84rem !important;
}

/* Purple primary buttons */
div.stButton > button[kind="primary"] {
    background: linear-gradient(90deg, #6c47ff 0%, #5661ff 100%) !important;
    color: #ffffff !important;
    border: 1px solid rgba(167, 139, 250, 0.45) !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    padding: 0.62rem 1.4rem !important;
    box-shadow: 0 6px 20px rgba(108, 71, 255, 0.38) !important;
    transition: all 0.18s ease !important;
}

div.stButton > button[kind="primary"]:hover:not(:disabled) {
    background: linear-gradient(90deg, #7c5aff 0%, #6873ff 100%) !important;
    box-shadow: 0 8px 26px rgba(108, 71, 255, 0.55) !important;
    transform: translateY(-1px);
}

div.stButton > button[kind="primary"]:disabled {
    background: #1b2240 !important;
    color: #64748b !important;
    border-color: rgba(148, 163, 184, 0.15) !important;
    box-shadow: none !important;
}

/* Empty state card */
.empty-quiz-card {
    background: linear-gradient(180deg, rgba(18, 24, 49, 0.92) 0%, rgba(13, 18, 38, 0.96) 100%);
    border: 1px solid rgba(139, 92, 246, 0.26);
    border-radius: 16px;
    padding: 1.4rem 1.5rem;
    margin-top: 0.25rem;
}

.empty-state-body {
    text-align: center;
    padding: 1.5rem 1rem 1.2rem 1rem;
    border: 1px dashed rgba(139, 92, 246, 0.28);
    border-radius: 12px;
    background: rgba(12, 16, 35, 0.65);
}

.empty-state-title {
    font-size: 1.08rem;
    font-weight: 700;
    color: #f8fafc;
    margin-top: 0.55rem;
}

.empty-state-desc {
    font-size: 0.9rem;
    color: #94a3b8;
    max-width: 620px;
    margin: 0.45rem auto 0 auto;
    line-height: 1.5;
}

/* Section headers & badges */
.panel-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 0.75rem;
}

.panel-title-wrap {
    display: flex;
    align-items: center;
    gap: 0.6rem;
    font-size: 1.12rem;
    font-weight: 700;
    color: #f8fafc;
}

.panel-badge {
    background: rgba(108, 71, 255, 0.22);
    border: 1px solid rgba(139, 92, 246, 0.4);
    color: #ddd6fe;
    border-radius: 999px;
    padding: 0.22rem 0.75rem;
    font-size: 0.78rem;
    font-weight: 600;
}

.q-header {
    display: flex;
    align-items: flex-start;
    justify-content: space-between;
    gap: 0.75rem;
    margin-bottom: 0.65rem;
}

.q-title-wrap {
    display: flex;
    align-items: flex-start;
    gap: 0.65rem;
}

.q-pill {
    background: linear-gradient(135deg, #6c47ff, #4f7cff);
    color: #ffffff;
    font-size: 0.78rem;
    font-weight: 700;
    padding: 0.2rem 0.55rem;
    border-radius: 7px;
    flex-shrink: 0;
    margin-top: 0.1rem;
}

.q-stem {
    font-size: 1rem;
    font-weight: 600;
    color: #f8fafc;
    line-height: 1.45;
}

.q-meta-pill {
    font-size: 0.76rem;
    font-weight: 600;
    padding: 0.2rem 0.65rem;
    border-radius: 999px;
    white-space: nowrap;
}

.q-meta-ok {
    background: rgba(16, 185, 129, 0.18);
    border: 1px solid rgba(16, 185, 129, 0.45);
    color: #6ee7b7;
}

.q-meta-bad {
    background: rgba(239, 68, 68, 0.18);
    border: 1px solid rgba(239, 68, 68, 0.45);
    color: #fca5a5;
}

/* Modern radio options */
div[role="radiogroup"] {
    gap: 0.52rem !important;
}

div[role="radiogroup"] > label {
    background: rgba(13, 18, 38, 0.92) !important;
    border: 1px solid rgba(148, 163, 184, 0.18) !important;
    border-radius: 10px !important;
    padding: 0.65rem 0.95rem !important;
    margin: 0 !important;
    width: 100% !important;
    cursor: pointer !important;
    transition: border-color 0.15s ease, background 0.15s ease !important;
}

div[role="radiogroup"] > label:hover {
    border-color: rgba(124, 92, 255, 0.6) !important;
    background: rgba(28, 35, 68, 0.9) !important;
}

div[role="radiogroup"] > label:has(input:checked) {
    border: 1.5px solid #7c5cff !important;
    background: linear-gradient(90deg, rgba(108, 71, 255, 0.28), rgba(79, 124, 255, 0.16)) !important;
    box-shadow: 0 0 0 1px rgba(124, 92, 255, 0.28) !important;
}

div[role="radiogroup"] > label p {
    color: #eef2ff !important;
    font-size: 0.94rem !important;
    font-weight: 500 !important;
}

/* Post-submission option boxes */
.option-box {
    padding: 0.62rem 0.95rem;
    border-radius: 10px;
    margin: 0.38rem 0;
    border: 1px solid rgba(148, 163, 184, 0.18);
    background-color: rgba(13, 18, 38, 0.85);
    color: #cbd5e1;
    font-size: 0.93rem;
}

.option-correct {
    background: rgba(16, 185, 129, 0.18) !important;
    border: 1.5px solid #10b981 !important;
    color: #d1fae5 !important;
    font-weight: 600;
}

.option-incorrect {
    background: rgba(239, 68, 68, 0.18) !important;
    border: 1.5px solid #ef4444 !important;
    color: #fee2e2 !important;
    font-weight: 600;
}

.explanation-box {
    margin-top: 0.65rem;
    padding: 0.72rem 0.95rem;
    border-radius: 10px;
    background: rgba(15, 23, 42, 0.75);
    border-left: 3px solid #7c5cff;
    color: #cbd5e1;
    font-size: 0.87rem;
    line-height: 1.48;
}

/* Results card */
.results-card {
    background: linear-gradient(180deg, rgba(22, 28, 58, 0.96) 0%, rgba(14, 19, 40, 0.98) 100%);
    border: 1px solid rgba(139, 92, 246, 0.32);
    border-radius: 16px;
    padding: 1.25rem 1.2rem;
    box-shadow: 0 12px 32px rgba(5, 8, 22, 0.55);
}

.results-score-row {
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 0.65rem;
    margin: 0.5rem 0 1.1rem 0;
}

.results-score-text {
    font-size: 1.65rem;
    font-weight: 800;
    color: #ffffff;
}

.results-pct-pill {
    background: rgba(16, 185, 129, 0.22);
    border: 1px solid rgba(52, 211, 153, 0.5);
    color: #6ee7b7;
    padding: 0.22rem 0.65rem;
    border-radius: 999px;
    font-size: 0.95rem;
    font-weight: 700;
}

.results-stat-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 0.55rem 0.15rem;
    border-top: 1px solid rgba(148, 163, 184, 0.14);
    font-size: 0.9rem;
    color: #cbd5e1;
}

.results-stat-val {
    font-weight: 700;
    color: #ffffff;
}
</style>
"""

BRAIN_LOGO_SVG = (
    '<svg width="56" height="56" viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg">'
    '<defs><linearGradient id="brainGrad" x1="8" y1="6" x2="56" y2="56" gradientUnits="userSpaceOnUse">'
    '<stop stop-color="#A78BFA"/><stop offset="0.55" stop-color="#6C47FF"/><stop offset="1" stop-color="#38BDF8"/>'
    '</linearGradient></defs>'
    '<circle cx="32" cy="28" r="22" fill="url(#brainGrad)" fill-opacity="0.14"/>'
    '<path d="M24 14C19.5 14 16 17.5 16 22C14 23 13 25.5 13 28C13 31 15 33.5 17.8 34.2C18.5 37.5 21.4 40 25 40H30V16C28.2 14.7 26.2 14 24 14Z" stroke="url(#brainGrad)" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/>'
    '<path d="M40 14C44.5 14 48 17.5 48 22C50 23 51 25.5 51 28C51 31 49 33.5 46.2 34.2C45.5 37.5 42.6 40 39 40H34V16C35.8 14.7 37.8 14 40 14Z" stroke="url(#brainGrad)" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/>'
    '<path d="M16 47C21 44.5 27 44.5 32 47.5C37 44.5 43 44.5 48 47V54C43 51.5 37 51.5 32 54.5C27 51.5 21 51.5 16 54V47Z" fill="url(#brainGrad)" fill-opacity="0.28" stroke="#60A5FA" stroke-width="2" stroke-linejoin="round"/>'
    '</svg>'
)

SIDEBAR_BOOKS_SVG = (
    '<svg width="110" height="72" viewBox="0 0 120 80" fill="none" xmlns="http://www.w3.org/2000/svg">'
    '<path d="M18 52L64 40L104 54L58 67L18 52Z" fill="#3B82F6" fill-opacity="0.72" stroke="#93C5FD" stroke-width="1.2"/>'
    '<path d="M18 52V60L58 75L104 61V54L58 67L18 52Z" fill="#1E3A8A" fill-opacity="0.88"/>'
    '<path d="M24 38L68 27L102 39L58 51L24 38Z" fill="#6C47FF" fill-opacity="0.82" stroke="#C4B5FD" stroke-width="1.2"/>'
    '<path d="M24 38V45L58 58L102 45V39L58 51L24 38Z" fill="#312E81" fill-opacity="0.92"/>'
    '<path d="M32 24L72 14L98 24L58 35L32 24Z" fill="#8B5CF6" fill-opacity="0.88" stroke="#DDD6FE" stroke-width="1.2"/>'
    '</svg>'
)

TROPHY_SVG = (
    '<svg width="68" height="68" viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg">'
    '<defs><linearGradient id="goldGrad" x1="16" y1="10" x2="48" y2="54" gradientUnits="userSpaceOnUse">'
    '<stop stop-color="#FDE047"/><stop offset="0.55" stop-color="#F59E0B"/><stop offset="1" stop-color="#D97706"/>'
    '</linearGradient></defs>'
    '<circle cx="32" cy="30" r="24" fill="#F59E0B" fill-opacity="0.14"/>'
    '<path d="M20 14H44V26C44 32.6 38.6 38 32 38C25.4 38 20 32.6 20 26V14Z" fill="url(#goldGrad)"/>'
    '<path d="M20 17H13C13 24 16 28 20 28" stroke="#FBBF24" stroke-width="2.6" stroke-linecap="round"/>'
    '<path d="M44 17H51C51 24 48 28 44 28" stroke="#FBBF24" stroke-width="2.6" stroke-linecap="round"/>'
    '<rect x="29" y="38" width="6" height="9" fill="#F59E0B"/>'
    '<rect x="22" y="47" width="20" height="5" rx="2.5" fill="url(#goldGrad)"/>'
    '<circle cx="14" cy="12" r="1.8" fill="#FDE047"/>'
    '<circle cx="51" cy="14" r="1.5" fill="#FDE047"/>'
    '<circle cx="49" cy="39" r="1.5" fill="#FDE047"/>'
    '</svg>'
)


@st.cache_resource(show_spinner=False)
def get_embedding_service() -> EmbeddingService:
    return EmbeddingService()


@st.cache_resource(show_spinner=False)
def get_vector_store() -> VectorStoreService:
    return VectorStoreService()


def get_retrieval_service() -> RetrievalService:
    return RetrievalService(
        embedding_service=get_embedding_service(),
        vector_store=get_vector_store(),
    )


@st.cache_resource(show_spinner=False)
def get_quiz_generator() -> QuizGeneratorService:
    return QuizGeneratorService()


def _init_session_state() -> None:
    defaults = {
        "processing_status": "Idle",
        "processing_detail": "Upload a PDF document to extract, embed, and index its contents.",
        "processing_error": None,
        "uploaded_file_sig": None,
        "active_doc_id": None,
        "active_doc_name": None,
        "doc_stats": None,
        "retrieved_chunks": [],
        "quiz_payload": None,
        "public_questions": [],
        "llm_provider": None,
        "quiz_id": "",
        "attempt_number": 1,
        "user_answers": {},
        "quiz_submitted": False,
        "evaluation_result": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _reset_quiz_state() -> None:
    st.session_state.retrieved_chunks = []
    st.session_state.quiz_payload = None
    st.session_state.public_questions = []
    st.session_state.llm_provider = None
    st.session_state.quiz_id = ""
    st.session_state.attempt_number = 1
    st.session_state.user_answers = {}
    st.session_state.quiz_submitted = False
    st.session_state.evaluation_result = None


def _render_status_badge(status: str, detail: str, container) -> None:
    css_class, icon, heading = {
        "Idle": ("status-idle", "•", "Awaiting PDF upload"),
        "Uploading": ("status-uploading", "↑", "Uploading PDF document..."),
        "Processing": ("status-processing", "⚙", "Processing & indexing document..."),
        "Ready": ("status-ready", "✓", "Document processed successfully!"),
        "Error": ("status-error", "!", "Document processing failed"),
    }.get(status, ("status-idle", "•", status))

    safe_heading = html.escape(heading)
    safe_detail = html.escape(detail)
    container.markdown(
        _clean_html(
            f"""
            <div class="status-banner {css_class}">
                <div class="status-icon">{icon}</div>
                <div>
                    <div class="status-heading">{safe_heading}</div>
                    <div class="status-sub">{safe_detail}</div>
                </div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )


def _process_uploaded_pdf(file_bytes: bytes, file_name: str, status_box) -> None:
    _reset_quiz_state()
    st.session_state.processing_error = None
    st.session_state.active_doc_id = None
    st.session_state.active_doc_name = None
    st.session_state.doc_stats = None

    st.session_state.processing_status = "Uploading"
    st.session_state.processing_detail = f"Uploading '{file_name}' ({len(file_bytes):,} bytes)..."
    _render_status_badge("Uploading", st.session_state.processing_detail, status_box)

    try:
        st.session_state.processing_status = "Processing"
        st.session_state.processing_detail = (
            "Extracting text with PyMuPDF, chunking (800/150), generating local embeddings, "
            "and storing vectors in ChromaDB..."
        )
        _render_status_badge("Processing", st.session_state.processing_detail, status_box)

        doc_id, chunks, stats = extract_and_chunk_pdf(
            file_bytes=file_bytes,
            file_name=file_name,
        )
        embedding_service = get_embedding_service()
        embeddings = embedding_service.embed_texts([chunk.text for chunk in chunks])

        vector_store = get_vector_store()
        vector_store.upsert_document(
            document_id=doc_id,
            chunks=chunks,
            embeddings=embeddings,
        )

        st.session_state.active_doc_id = doc_id
        st.session_state.active_doc_name = file_name
        st.session_state.doc_stats = stats
        st.session_state.processing_status = "Ready"
        st.session_state.processing_detail = (
            f"Ready to generate your quiz. Indexed '{file_name}' "
            f"({stats['non_empty_pages']}/{stats['page_count']} pages, {stats['chunk_count']} chunks)."
        )
        _render_status_badge("Ready", st.session_state.processing_detail, status_box)
    except PDFProcessingError as exc:
        st.session_state.processing_status = "Error"
        st.session_state.processing_detail = str(exc)
        st.session_state.processing_error = str(exc)
        _render_status_badge("Error", str(exc), status_box)
    except Exception as exc:
        msg = f"Unexpected error while processing PDF: {exc}"
        st.session_state.processing_status = "Error"
        st.session_state.processing_detail = msg
        st.session_state.processing_error = msg
        _render_status_badge("Error", msg, status_box)


def _handle_generate_quiz(topic_query: str) -> None:
    doc_id: Optional[str] = st.session_state.active_doc_id
    if not doc_id:
        st.error("Please upload and process a valid PDF first.")
        return

    with st.spinner("Retrieving top 5 semantic chunks and generating 5 MCQs with Gemini..."):
        try:
            retrieval_service = get_retrieval_service()
            retrieved = retrieval_service.retrieve_top_chunks(
                document_id=doc_id,
                query=topic_query,
                top_k=TOP_K_CHUNKS,
            )
            quiz_generator = get_quiz_generator()
            payload, provider_label = quiz_generator.generate_quiz(retrieved)
        except InsufficientContextError as exc:
            st.error(f"Insufficient document information: {exc}")
            return
        except LLMUnavailableError as exc:
            st.error(str(exc))
            return
        except QuizGenerationError as exc:
            st.error(f"Quiz generation failed: {exc}")
            return
        except Exception as exc:
            st.error(f"Unexpected error during quiz generation: {exc}")
            return

    st.session_state.retrieved_chunks = retrieved
    st.session_state.quiz_payload = payload
    st.session_state.public_questions = to_public_questions(payload)
    st.session_state.llm_provider = provider_label
    st.session_state.quiz_id = uuid.uuid4().hex[:8]
    st.session_state.attempt_number = 1
    st.session_state.user_answers = {idx: None for idx in range(len(payload.questions))}
    st.session_state.quiz_submitted = False
    st.session_state.evaluation_result = None


def _current_workflow_step() -> int:
    if st.session_state.quiz_submitted:
        return 5
    if st.session_state.public_questions:
        return 4
    if st.session_state.processing_status == "Ready":
        return 3
    if st.session_state.processing_status in ("Uploading", "Processing"):
        return 2
    return 1


def _render_sidebar() -> None:
    current_step = _current_workflow_step()
    steps = [
        ("1", "Upload PDF", "Add your document"),
        ("2", "Process Document", "Extract & Index"),
        ("3", "Generate Quiz", "Get 5 MCQs"),
        ("4", "Take Quiz", "Answer Questions"),
        ("5", "View Results", "Check Your Score"),
    ]

    with st.sidebar:
        st.markdown(
            _clean_html(
                f"""
                <div class="sidebar-brand">
                    {BRAIN_LOGO_SVG}
                    <div class="sidebar-brand-title">RAG MCQ<br/>Quiz Generator</div>
                    <div class="sidebar-brand-sub">Upload a PDF and take a smart quiz powered by RAG</div>
                </div>
                """
            ),
            unsafe_allow_html=True,
        )

        rows_html = ['<div class="stepper-wrap">']
        for idx, (num, title, subtitle) in enumerate(steps, start=1):
            if idx < current_step:
                cls = "step-row step-done"
                marker = "✓"
            elif idx == current_step:
                cls = "step-row step-active"
                marker = num
            else:
                cls = "step-row"
                marker = num

            rows_html.append(
                f'<div class="{cls}">'
                f'<div class="step-circle">{marker}</div>'
                f'<div>'
                f'<div class="step-title">{html.escape(title)}</div>'
                f'<div class="step-sub">{html.escape(subtitle)}</div>'
                f'</div>'
                f'</div>'
            )
        rows_html.append("</div>")
        st.markdown("".join(rows_html), unsafe_allow_html=True)

        st.markdown(
            f'<div class="sidebar-books">{SIDEBAR_BOOKS_SVG}</div>',
            unsafe_allow_html=True,
        )


def _render_header() -> None:
    st.markdown(
        _clean_html(
            """
            <div class="hero-banner">
                <div class="hero-left">
                    <span style="font-size:1.75rem;line-height:1;">✨</span>
                    <div>
                        <div class="hero-title">RAG MCQ Quiz Generator</div>
                        <div class="hero-subtitle">Intelligent Quiz Generation from Your PDF Document</div>
                    </div>
                </div>
                <div class="gemini-pill">
                    <span style="color:#60a5fa;font-weight:800;">G</span>
                    <span>Powered by Gemini</span>
                </div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )


def _render_how_it_works() -> None:
    st.markdown(
        _clean_html(
            """
            <div class="how-card">
                <div class="how-title"><span>💡</span><span>How It Works?</span></div>
                <div class="how-item">
                    <span class="how-num" style="background:#10b981;">1</span>
                    <span>Upload a PDF document</span>
                </div>
                <div class="how-item">
                    <span class="how-num" style="background:#3b82f6;">2</span>
                    <span>We'll find relevant content using RAG</span>
                </div>
                <div class="how-item">
                    <span class="how-num" style="background:#7c5cff;">3</span>
                    <span>Generate 5 MCQs from your document</span>
                </div>
                <div class="how-item">
                    <span class="how-num" style="background:#f59e0b;">4</span>
                    <span>Take the quiz and get your score</span>
                </div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )


def _render_empty_state() -> None:
    if st.session_state.processing_status == "Ready" and st.session_state.active_doc_name:
        safe_doc = html.escape(st.session_state.active_doc_name)
        badge_text = "Ready to Generate"
        title_text = "Document Ready for Quiz Generation"
        desc_text = (
            f"'{safe_doc}' is processed and indexed in ChromaDB. Click the Generate Quiz "
            "button above to retrieve the top 5 relevant passages and create your 5-question quiz."
        )
        icon_char = "✨"
    else:
        badge_text = "0 Questions"
        title_text = "No Quiz Generated Yet"
        desc_text = (
            "Upload a PDF document above to extract text, generate local embeddings, and index "
            "chunks in ChromaDB. Once processing completes, click Generate Quiz to begin."
        )
        icon_char = "📄"

    st.markdown(
        _clean_html(
            f"""
            <div class="empty-quiz-card">
                <div class="panel-header">
                    <div class="panel-title-wrap">
                        <span style="background:rgba(108,71,255,0.28);border:1px solid rgba(167,139,250,0.45);width:30px;height:30px;border-radius:999px;display:inline-flex;align-items:center;justify-content:center;font-size:0.95rem;">?</span>
                        <span>Quiz Questions</span>
                    </div>
                    <div class="panel-badge">{badge_text}</div>
                </div>
                <div class="empty-state-body">
                    <div style="font-size:2rem;line-height:1;">{icon_char}</div>
                    <div class="empty-state-title">{title_text}</div>
                    <div class="empty-state-desc">{desc_text}</div>
                </div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )


def _render_quiz_form() -> None:
    questions = st.session_state.public_questions
    quiz_id = st.session_state.quiz_id
    attempt = st.session_state.attempt_number

    answered_count = sum(
        1 for idx in range(len(questions)) if st.session_state.user_answers.get(idx) is not None
    )

    st.markdown(
        _clean_html(
            f"""
            <div class="panel-header">
                <div class="panel-title-wrap">
                    <span style="background:rgba(108,71,255,0.28);border:1px solid rgba(167,139,250,0.45);width:30px;height:30px;border-radius:999px;display:inline-flex;align-items:center;justify-content:center;font-size:0.95rem;">?</span>
                    <span>Quiz Questions</span>
                </div>
                <div class="panel-badge">{len(questions)} Questions &bull; {answered_count}/{len(questions)} Answered</div>
            </div>
            """
        ),
        unsafe_allow_html=True,
    )

    if st.session_state.llm_provider:
        st.caption(
            f"Grounded in top {len(st.session_state.retrieved_chunks)} retrieved chunks "
            f"from '{st.session_state.active_doc_name}' | Generator: {st.session_state.llm_provider}"
        )

    for q in questions:
        with st.container(border=True):
            st.markdown(
                _clean_html(
                    f"""
                    <div class="q-header">
                        <div class="q-title-wrap">
                            <span class="q-pill">Q{q.index + 1}</span>
                            <div class="q-stem">{html.escape(q.question)}</div>
                        </div>
                    </div>
                    """
                ),
                unsafe_allow_html=True,
            )

            option_keys: list[OptionKey] = ["A", "B", "C", "D"]
            current_selection = st.session_state.user_answers.get(q.index)
            default_idx = (
                option_keys.index(current_selection) if current_selection in option_keys else None
            )

            selected = st.radio(
                label=f"Select an answer for Question {q.index + 1}",
                options=option_keys,
                index=default_idx,
                format_func=lambda key, opts=q.options: f"{key}. {opts[key]}",
                key=f"radio_{quiz_id}_{attempt}_{q.index}",
                label_visibility="collapsed",
            )
            st.session_state.user_answers[q.index] = selected

    if st.button("Submit Quiz", type="primary", use_container_width=True):
        unanswered = [
            idx + 1
            for idx in range(len(questions))
            if st.session_state.user_answers.get(idx) is None
        ]
        if unanswered:
            missing = ", ".join(f"Q{num}" for num in unanswered)
            st.warning(
                f"Please select an answer for all 5 questions before submitting ({missing})."
            )
            return

        if st.session_state.quiz_submitted:
            st.info("This quiz has already been submitted.")
            return

        result = evaluate_quiz(
            quiz=st.session_state.quiz_payload,
            user_answers=st.session_state.user_answers,
        )
        st.session_state.evaluation_result = result
        st.session_state.quiz_submitted = True
        st.rerun()


def _performance_label(percentage: float) -> str:
    if percentage >= 80:
        return "Great Job!"
    if percentage >= 60:
        return "Good Effort!"
    return "Keep Practicing!"


def _render_evaluation_results() -> None:
    result = st.session_state.evaluation_result
    if not result:
        return

    col_questions, col_results = st.columns([2.05, 1.0], gap="large")

    with col_questions:
        st.markdown(
            _clean_html(
                f"""
                <div class="panel-header">
                    <div class="panel-title-wrap">
                        <span style="background:rgba(108,71,255,0.28);border:1px solid rgba(167,139,250,0.45);width:30px;height:30px;border-radius:999px;display:inline-flex;align-items:center;justify-content:center;font-size:0.95rem;">?</span>
                        <span>Quiz Review</span>
                    </div>
                    <div class="panel-badge">{result.total_questions} Questions &bull; Submitted</div>
                </div>
                """
            ),
            unsafe_allow_html=True,
        )

        for item in result.results:
            with st.container(border=True):
                meta_cls = "q-meta-ok" if item.is_correct else "q-meta-bad"
                badge_text = "✓ Correct" if item.is_correct else "✗ Incorrect"
                st.markdown(
                    _clean_html(
                        f"""
                        <div class="q-header">
                            <div class="q-title-wrap">
                                <span class="q-pill">Q{item.question_number}</span>
                                <div class="q-stem">{html.escape(item.question)}</div>
                            </div>
                            <span class="q-meta-pill {meta_cls}">{badge_text} &bull; Page {item.source_page}</span>
                        </div>
                        """
                    ),
                    unsafe_allow_html=True,
                )

                for key in ("A", "B", "C", "D"):
                    option_text = html.escape(item.options[key])
                    is_correct_option = key == item.correct_answer
                    is_selected_wrong = (key == item.selected_answer) and not item.is_correct

                    css_class = "option-box"
                    tag = ""
                    if is_correct_option:
                        css_class += " option-correct"
                        tag = " &nbsp;✓ Correct Answer"
                        if key == item.selected_answer:
                            tag = " &nbsp;✓ Your Answer (Correct)"
                    elif is_selected_wrong:
                        css_class += " option-incorrect"
                        tag = " &nbsp;✗ Your Answer"

                    st.markdown(
                        f'<div class="{css_class}"><strong>{key}.</strong> {option_text}{tag}</div>',
                        unsafe_allow_html=True,
                    )

                selected_display = item.selected_answer or "Not answered"
                safe_explanation = html.escape(item.explanation)
                st.markdown(
                    _clean_html(
                        f"""
                        <div class="explanation-box">
                            <strong>Your Selected Answer:</strong> <code>{selected_display}</code> &nbsp;|&nbsp;
                            <strong>Correct Answer:</strong> <code>{item.correct_answer}</code><br/>
                            <strong>Explanation:</strong> {safe_explanation}
                        </div>
                        """
                    ),
                    unsafe_allow_html=True,
                )

    with col_results:
        perf = _performance_label(result.percentage)
        st.markdown(
            _clean_html(
                f"""
                <div class="results-card">
                    <div style="display:flex;align-items:center;gap:0.55rem;font-size:1.12rem;font-weight:700;color:#ffffff;">
                        <span>🏆</span><span>Your Results</span>
                    </div>
                    <div style="text-align:center;margin:0.85rem 0 0.25rem 0;">{TROPHY_SVG}</div>
                    <div class="results-score-row">
                        <span class="results-score-text">Score: {result.score_out_of_5} / {result.total_questions}</span>
                        <span class="results-pct-pill">{result.percentage:.0f}%</span>
                    </div>
                    <div class="results-stat-row">
                        <span><span style="color:#34d399;font-weight:700;">✓</span>&nbsp; Correct Answers</span>
                        <span class="results-stat-val">{result.correct_count}</span>
                    </div>
                    <div class="results-stat-row">
                        <span><span style="color:#f87171;font-weight:700;">✗</span>&nbsp; Incorrect Answers</span>
                        <span class="results-stat-val">{result.incorrect_count}</span>
                    </div>
                    <div class="results-stat-row">
                        <span><span style="color:#a78bfa;font-weight:700;">★</span>&nbsp; Your Performance</span>
                        <span class="results-stat-val">{perf}</span>
                    </div>
                </div>
                """
            ),
            unsafe_allow_html=True,
        )

        st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)
        st.progress(result.score_out_of_5 / result.total_questions)

        if st.button("Retake Quiz", type="primary", use_container_width=True):
            st.session_state.quiz_submitted = False
            st.session_state.evaluation_result = None
            st.session_state.user_answers = {
                idx: None for idx in range(result.total_questions)
            }
            st.session_state.attempt_number += 1
            st.rerun()

        st.caption("Submission locked for this attempt. Click Retake Quiz to try again.")


def main() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    _init_session_state()

    _render_sidebar()
    _render_header()

    upload_col, how_col = st.columns([2.05, 1.0], gap="large")

    with upload_col:
        uploaded_file = st.file_uploader(
            "Upload Your PDF",
            type=["pdf"],
            help="Drag and drop your PDF file here, or click to browse. Extracted locally via PyMuPDF (chunk size 800, overlap 150).",
        )

    with how_col:
        _render_how_it_works()

    status_placeholder = st.empty()

    if uploaded_file is not None:
        file_bytes = uploaded_file.getvalue()
        file_sig = (
            uploaded_file.name,
            len(file_bytes),
            hashlib.sha256(file_bytes).hexdigest(),
        )
        if st.session_state.uploaded_file_sig != file_sig:
            st.session_state.uploaded_file_sig = file_sig
            _process_uploaded_pdf(file_bytes, uploaded_file.name, status_placeholder)
        else:
            _render_status_badge(
                st.session_state.processing_status,
                st.session_state.processing_detail,
                status_placeholder,
            )
    else:
        _render_status_badge(
            st.session_state.processing_status,
            st.session_state.processing_detail,
            status_placeholder,
        )

    if st.session_state.processing_error:
        st.error(st.session_state.processing_error)

    gen_col, topic_col = st.columns([1.0, 2.05], gap="medium")
    can_generate = st.session_state.processing_status == "Ready" and bool(
        st.session_state.active_doc_id
    )

    with topic_col:
        topic_query = st.text_input(
            "Optional Focus Topic",
            placeholder="Leave blank for core concepts, or enter a topic from your PDF...",
            label_visibility="collapsed",
        )

    with gen_col:
        if st.button(
            "Generate Quiz",
            type="primary",
            disabled=not can_generate,
            use_container_width=True,
        ):
            _handle_generate_quiz(topic_query)

    if st.session_state.public_questions:
        if st.session_state.quiz_submitted:
            _render_evaluation_results()
        else:
            _render_quiz_form()
    else:
        _render_empty_state()


if __name__ == "__main__":
    main()
