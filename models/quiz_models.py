"""Pydantic data models for documents, retrieval, quizzes, and evaluation."""

from __future__ import annotations

import re
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator, model_validator

OptionKey = Literal["A", "B", "C", "D"]


def _normalize_text(value: str) -> str:
    return re.sub(r"\s+", " ", value.strip().lower())


class DocumentChunk(BaseModel):
    """Represents a single text chunk extracted from a PDF page."""

    chunk_id: str
    text: str
    document_id: str
    document_name: str
    page_number: int = Field(ge=1)
    chunk_index: int = Field(ge=0)


class RetrievedChunk(BaseModel):
    """Represents a chunk returned by semantic similarity search."""

    chunk_id: str
    text: str
    document_id: str
    document_name: str
    page_number: int = Field(ge=1)
    chunk_index: int = Field(ge=0)
    distance: float


class MCQOptions(BaseModel):
    """Four distinct multiple-choice options labeled A through D."""

    A: str
    B: str
    C: str
    D: str

    @field_validator("A", "B", "C", "D")
    @classmethod
    def must_not_be_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Each option (A, B, C, D) must be non-empty.")
        return cleaned

    @model_validator(mode="after")
    def options_must_be_distinct(self) -> "MCQOptions":
        normalized = [
            _normalize_text(self.A),
            _normalize_text(self.B),
            _normalize_text(self.C),
            _normalize_text(self.D),
        ]
        if len(set(normalized)) != 4:
            raise ValueError("All four options (A, B, C, D) must be distinct.")
        return self

    def as_dict(self) -> dict[str, str]:
        return {"A": self.A, "B": self.B, "C": self.C, "D": self.D}


class MCQQuestion(BaseModel):
    """A single validated multiple-choice question with answer key and citation."""

    question: str
    options: MCQOptions
    correct_answer: OptionKey
    explanation: str
    source_page: int = Field(ge=1)

    @field_validator("question", "explanation")
    @classmethod
    def text_must_not_be_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Question and explanation must be non-empty.")
        return cleaned


class GeneratedQuizPayload(BaseModel):
    """Structured LLM output representing either 5 MCQs or an insufficient-info signal."""

    sufficient_information: bool = True
    insufficient_reason: str = ""
    questions: list[MCQQuestion] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_quiz_completeness(self) -> "GeneratedQuizPayload":
        if not self.sufficient_information:
            if not self.insufficient_reason.strip():
                self.insufficient_reason = (
                    "The uploaded document does not contain enough clear information "
                    "to generate 5 distinct, unambiguous multiple-choice questions."
                )
            return self

        if len(self.questions) != 5:
            raise ValueError(
                f"Expected exactly 5 questions, but received {len(self.questions)}."
            )

        normalized_stems = [_normalize_text(q.question) for q in self.questions]
        if len(set(normalized_stems)) != 5:
            raise ValueError("All 5 questions must be distinct and non-repeated.")

        return self


class QuizQuestionPublic(BaseModel):
    """Client-safe question representation excluding answers and explanations."""

    index: int
    question: str
    options: dict[str, str]


class QuestionEvaluation(BaseModel):
    """Per-question evaluation details shown after quiz submission."""

    question_number: int
    question: str
    options: dict[str, str]
    selected_answer: Optional[OptionKey]
    correct_answer: OptionKey
    is_correct: bool
    explanation: str
    source_page: int


class QuizEvaluationResult(BaseModel):
    """Aggregated quiz evaluation metrics and per-question breakdown."""

    total_questions: int
    correct_count: int
    incorrect_count: int
    score_out_of_5: int
    percentage: float
    results: list[QuestionEvaluation]
