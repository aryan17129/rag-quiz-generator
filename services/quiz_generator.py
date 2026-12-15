"""RAG-based MCQ generation service using Google Gemini (gemini-3.5-flash-lite)."""

from __future__ import annotations

import json
import re
import time
from typing import Optional

from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from pydantic import ValidationError

from config import (
    GEMINI_MODEL,
    MAX_API_RETRIES,
    MAX_GENERATION_RETRIES,
    MIN_CONTEXT_CHARS,
    NUM_QUESTIONS,
    get_gemini_api_key,
    get_gemini_model,
)
from models.quiz_models import (
    GeneratedQuizPayload,
    QuizQuestionPublic,
    RetrievedChunk,
)


class QuizGenerationError(Exception):
    """Base error raised when MCQ generation fails."""


class InsufficientContextError(QuizGenerationError):
    """Raised when retrieved chunks lack enough information for 5 valid MCQs."""


class LLMUnavailableError(QuizGenerationError):
    """Raised when the Gemini API cannot serve requests."""


def to_public_questions(quiz: GeneratedQuizPayload) -> list[QuizQuestionPublic]:
    """Strip answer keys and explanations before exposing questions to UI widgets."""
    return [
        QuizQuestionPublic(
            index=idx,
            question=q.question,
            options=q.options.as_dict(),
        )
        for idx, q in enumerate(quiz.questions)
    ]


def _format_context(chunks: list[RetrievedChunk]) -> str:
    sections: list[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        sections.append(
            f"[Chunk {idx} | Document: {chunk.document_name} | Page: {chunk.page_number}]\n"
            f"{chunk.text}"
        )
    return "\n\n---\n\n".join(sections)


def _build_prompt(
    chunks: list[RetrievedChunk],
    validation_feedback: Optional[str] = None,
) -> str:
    context_block = _format_context(chunks)
    allowed_pages = sorted({chunk.page_number for chunk in chunks})
    pages_str = ", ".join(str(p) for p in allowed_pages)

    prompt = f"""You are an expert educational assessment designer.
Generate a multiple-choice quiz strictly and exclusively from the retrieved document chunks below.

CRITICAL RULES:
1. Use ONLY facts explicitly present in the provided chunks. Never use external knowledge.
2. Generate EXACTLY {NUM_QUESTIONS} distinct, non-overlapping, unambiguous questions.
3. Difficulty must be easy-to-moderate.
4. Each question must have 4 distinct options labeled "A", "B", "C", "D" and exactly one correct answer ("A", "B", "C", or "D").
5. Each question must include a concise explanation grounded in the text and an integer "source_page" chosen strictly from these retrieved page numbers: [{pages_str}].
6. If the provided chunks do NOT contain enough clear, distinct factual information to write {NUM_QUESTIONS} unambiguous questions without guessing or external knowledge, set "sufficient_information" to false, explain why in "insufficient_reason", and return "questions": [].
7. Return ONLY valid JSON matching this exact schema (no markdown fences, no commentary):

{{
  "sufficient_information": true,
  "insufficient_reason": "",
  "questions": [
    {{
      "question": "Clear question stem?",
      "options": {{
        "A": "First option",
        "B": "Second option",
        "C": "Third option",
        "D": "Fourth option"
      }},
      "correct_answer": "A",
      "explanation": "Short factual explanation based on the text.",
      "source_page": {allowed_pages[0]}
    }}
  ]
}}

RETRIEVED CONTEXT CHUNKS:
{context_block}
"""
    if validation_feedback:
        prompt += (
            "\nPREVIOUS ATTEMPT FAILED VALIDATION. FIX ALL ISSUES BELOW AND RETURN VALID JSON:\n"
            f"{validation_feedback}\n"
        )
    return prompt


def _extract_json_text(raw_text: str) -> str:
    cleaned = raw_text.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, flags=re.DOTALL)
    if fenced:
        return fenced.group(1).strip()

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        return cleaned[start : end + 1]
    return cleaned


def _validate_payload(
    raw_text: str,
    allowed_pages: set[int],
) -> GeneratedQuizPayload:
    json_text = _extract_json_text(raw_text)
    data = json.loads(json_text)
    payload = GeneratedQuizPayload.model_validate(data)

    if payload.sufficient_information:
        for idx, question in enumerate(payload.questions, start=1):
            if question.source_page not in allowed_pages:
                raise ValueError(
                    f"Question {idx} cites source_page={question.source_page}, "
                    f"which is not among retrieved pages {sorted(allowed_pages)}."
                )

    return payload


def _is_transient_gemini_error(exc: Exception) -> bool:
    """Return True for temporary 429 (rate limit) or 503 (service unavailable) errors."""
    if isinstance(exc, genai_errors.APIError):
        if getattr(exc, "code", None) in (429, 503):
            return True

    status_code = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    if status_code in (429, 503):
        return True

    message = str(exc).lower()
    transient_markers = (
        "429",
        "503",
        "resource_exhausted",
        "unavailable",
        "overloaded",
        "too many requests",
        "service unavailable",
    )
    return any(marker in message for marker in transient_markers)


class QuizGeneratorService:
    """Generates validated 5-question MCQs from retrieved chunks using Gemini."""

    def __init__(
        self,
        gemini_model: str = GEMINI_MODEL,
        max_retries: int = MAX_GENERATION_RETRIES,
        max_api_retries: int = MAX_API_RETRIES,
    ) -> None:
        self.gemini_model = gemini_model or get_gemini_model()
        self.max_retries = max_retries
        self.max_api_retries = max_api_retries

    def _call_gemini(self, prompt: str, api_key: str) -> str:
        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model=self.gemini_model,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.2,
                response_mime_type="application/json",
            ),
        )
        text = getattr(response, "text", None)
        if not text:
            raise RuntimeError("Gemini returned an empty response.")
        return text

    def _call_gemini_with_retries(self, prompt: str, api_key: str) -> str:
        """Call Gemini while retrying temporary 429 and 503 errors up to max_api_retries."""
        last_exc: Optional[Exception] = None
        for retry_idx in range(self.max_api_retries + 1):
            try:
                return self._call_gemini(prompt, api_key)
            except Exception as exc:
                last_exc = exc
                if _is_transient_gemini_error(exc) and retry_idx < self.max_api_retries:
                    delay_seconds = min(2 ** retry_idx, 8)
                    time.sleep(delay_seconds)
                    continue
                if _is_transient_gemini_error(exc):
                    raise LLMUnavailableError(
                        f"Gemini API ({self.gemini_model}) returned a temporary "
                        f"429/503 error after {self.max_api_retries} retries: {exc}"
                    ) from exc
                raise LLMUnavailableError(
                    f"Gemini API ({self.gemini_model}) request failed: {exc}"
                ) from exc

        raise LLMUnavailableError(
            f"Gemini API ({self.gemini_model}) request failed: {last_exc}"
        )

    def generate_quiz(
        self,
        retrieved_chunks: list[RetrievedChunk],
    ) -> tuple[GeneratedQuizPayload, str]:
        """Generate 5 validated MCQs strictly from retrieved_chunks using Gemini."""
        if not retrieved_chunks:
            raise InsufficientContextError(
                "No relevant document chunks were retrieved for quiz generation."
            )

        total_context_chars = sum(len(chunk.text.strip()) for chunk in retrieved_chunks)
        if total_context_chars < MIN_CONTEXT_CHARS:
            raise InsufficientContextError(
                "Retrieved document context is too brief to generate 5 distinct MCQs."
            )

        gemini_api_key = get_gemini_api_key()
        if not gemini_api_key:
            raise LLMUnavailableError(
                "GEMINI_API_KEY is not configured. Please set it in your .env file."
            )

        allowed_pages = {chunk.page_number for chunk in retrieved_chunks}
        provider_label = f"Gemini ({self.gemini_model})"
        feedback: Optional[str] = None
        last_validation_error: Optional[Exception] = None

        for attempt in range(1, self.max_retries + 1):
            prompt = _build_prompt(retrieved_chunks, validation_feedback=feedback)
            raw_text = self._call_gemini_with_retries(prompt, gemini_api_key)

            try:
                payload = _validate_payload(raw_text, allowed_pages=allowed_pages)
            except (json.JSONDecodeError, ValidationError, ValueError) as exc:
                last_validation_error = exc
                feedback = f"Attempt {attempt} validation error: {exc}"
                continue

            if not payload.sufficient_information:
                raise InsufficientContextError(payload.insufficient_reason)

            return payload, provider_label

        raise QuizGenerationError(
            f"{provider_label} failed to produce valid quiz JSON after "
            f"{self.max_retries} attempts: {last_validation_error}"
        )
