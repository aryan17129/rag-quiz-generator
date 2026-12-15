"""Quiz evaluation service comparing submitted answers against the answer key."""

from __future__ import annotations

from typing import Optional

from models.quiz_models import (
    GeneratedQuizPayload,
    OptionKey,
    QuestionEvaluation,
    QuizEvaluationResult,
)


def evaluate_quiz(
    quiz: GeneratedQuizPayload,
    user_answers: dict[int, Optional[OptionKey]],
) -> QuizEvaluationResult:
    """Evaluate user answers against the server-side quiz answer key."""
    results: list[QuestionEvaluation] = []
    correct_count = 0

    for idx, question in enumerate(quiz.questions):
        selected = user_answers.get(idx)
        is_correct = selected == question.correct_answer
        if is_correct:
            correct_count += 1

        results.append(
            QuestionEvaluation(
                question_number=idx + 1,
                question=question.question,
                options=question.options.as_dict(),
                selected_answer=selected,
                correct_answer=question.correct_answer,
                is_correct=is_correct,
                explanation=question.explanation,
                source_page=question.source_page,
            )
        )

    total_questions = len(quiz.questions)
    incorrect_count = total_questions - correct_count
    percentage = round((correct_count / total_questions) * 100, 2) if total_questions else 0.0

    return QuizEvaluationResult(
        total_questions=total_questions,
        correct_count=correct_count,
        incorrect_count=incorrect_count,
        score_out_of_5=correct_count,
        percentage=percentage,
        results=results,
    )
