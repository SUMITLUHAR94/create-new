"""Automatic MCQ quiz generation, validation, grading, and retake service."""

from __future__ import annotations

from typing import Any

from config import PASS_SCORE_PERCENTAGE
from database.db import DatabaseManager
from services.document_service import DocumentService
from services.gemini_service import GeminiService
from utils.prompts import build_quiz_prompt, infer_difficulty_from_prompt
from utils.validators import ValidationError, validate_quiz_json


class QuizServiceError(Exception):
    """Raised when quiz generation or grading fails."""


class QuizService:
    """Generates validated MCQ quizzes from notes and records results in SQLite."""

    def __init__(
        self,
        db: DatabaseManager,
        document_service: DocumentService,
        gemini_service: GeminiService,
    ) -> None:
        self.db = db
        self.document_service = document_service
        self.gemini_service = gemini_service

    def generate_quiz(
        self,
        document_id: str,
        quiz_difficulty: str = "Medium",
        global_difficulty: str = "Auto",
        num_questions: int = 5,
        max_retries: int = 3,
        user_prompt: str = "",
    ) -> dict[str, Any]:
        """Generate, validate, and persist a new MCQ quiz from the selected note."""
        resolved_difficulty = (
            infer_difficulty_from_prompt(user_prompt)
            if global_difficulty in ("Auto", "") or (user_prompt or "").strip()
            else global_difficulty
        )
        doc = self.document_service.db.get_document_by_id(document_id)
        if not doc:
            raise QuizServiceError("Selected document was not found.")

        notes_content = self.document_service.get_document_content(document_id)
        if not notes_content:
            raise QuizServiceError(
                f"No stored text found for '{doc['filename']}'. Cannot generate quiz."
            )

        prompt = build_quiz_prompt(
            document_name=doc["filename"],
            notes_content=notes_content,
            quiz_difficulty=quiz_difficulty,
            global_difficulty=resolved_difficulty,
            num_questions=num_questions,
            user_prompt=user_prompt,
        )

        last_error: Exception | None = None
        questions: list[dict[str, Any]] | None = None

        for attempt in range(1, max_retries + 1):
            try:
                raw_json = self.gemini_service.generate_json(prompt, temperature=0.2)
                questions = validate_quiz_json(
                    raw_json,
                    expected_count=num_questions,
                    default_difficulty=quiz_difficulty,
                )
                break
            except ValidationError as exc:
                last_error = exc
                if attempt == max_retries:
                    break

        if not questions:
            raise QuizServiceError(
                f"Failed to generate valid quiz JSON after {max_retries} attempt(s): {last_error}"
            )

        quiz_name = f"{doc['filename']} ({quiz_difficulty} - {len(questions)}Q)"
        quiz_id = self.db.create_quiz(
            quiz_name=quiz_name,
            document_id=document_id,
            difficulty=quiz_difficulty,
            questions=questions,
        )

        return {
            "quiz_id": quiz_id,
            "quiz_name": quiz_name,
            "document_id": document_id,
            "document_name": doc["filename"],
            "difficulty": quiz_difficulty,
            "total_questions": len(questions),
            "questions": questions,
        }

    def create_retake_quiz(
        self,
        source_quiz: dict[str, Any],
        questions_subset: list[dict[str, Any]],
        label: str = "Retake",
    ) -> dict[str, Any]:
        """Create a retake using only questions stored for the source quiz."""
        if not questions_subset:
            raise QuizServiceError("No questions available for retake.")

        source_id = str(source_quiz.get("quiz_id", "")).strip()
        stored_source = self.db.get_quiz(source_id) if source_id else None
        if not stored_source:
            raise QuizServiceError("Source quiz was not found.")

        canonical_questions = {
            question["question"]: question
            for question in stored_source["questions"]
            if isinstance(question, dict) and isinstance(question.get("question"), str)
        }
        selected_questions: list[dict[str, Any]] = []
        seen_questions: set[str] = set()
        for question in questions_subset:
            if not isinstance(question, dict):
                raise QuizServiceError("Retake questions must match the source quiz.")
            question_text = question.get("question")
            if not isinstance(question_text, str) or question_text not in canonical_questions:
                raise QuizServiceError("Retake questions must match the source quiz.")
            if question_text in seen_questions:
                raise QuizServiceError("Retake questions cannot contain duplicates.")
            seen_questions.add(question_text)
            selected_questions.append(canonical_questions[question_text])

        quiz_name = f"{stored_source['document_name']} ({label} - {len(selected_questions)}Q)"
        quiz_id = self.db.create_quiz(
            quiz_name=quiz_name,
            document_id=stored_source["document_id"],
            difficulty=stored_source["difficulty"],
            questions=selected_questions,
        )
        return {
            "quiz_id": quiz_id,
            "quiz_name": quiz_name,
            "document_id": stored_source["document_id"],
            "document_name": stored_source["document_name"],
            "difficulty": stored_source["difficulty"],
            "total_questions": len(selected_questions),
            "questions": selected_questions,
        }

    def grade_and_save_quiz(
        self,
        quiz_id: str,
        user_answers: dict[int | str, str],
    ) -> dict[str, Any]:
        """Grade answers against the quiz stored in SQLite and save the attempt."""
        quiz = self.db.get_quiz(quiz_id)
        if not quiz:
            raise QuizServiceError("Quiz was not found.")
        questions = quiz.get("questions")
        if not isinstance(questions, list) or not questions:
            raise QuizServiceError("Quiz has no questions to grade.")
        if not isinstance(user_answers, dict):
            raise QuizServiceError("Quiz answers must be provided as an object.")

        total = len(questions)

        correct_count = 0
        answer_records: list[dict[str, Any]] = []
        detailed_review: list[dict[str, Any]] = []
        normalized_answers: dict[int, str] = {}
        for raw_index, raw_answer in user_answers.items():
            try:
                index = int(raw_index)
            except (TypeError, ValueError) as exc:
                raise QuizServiceError("Quiz answer indexes must be valid question numbers.") from exc
            if index < 0 or index >= total or index in normalized_answers:
                raise QuizServiceError("Quiz answers contain an invalid or duplicate question number.")
            if not isinstance(raw_answer, str):
                raise QuizServiceError("Quiz answers must be option letters.")
            selected = raw_answer.strip().upper()
            if selected and selected not in {"A", "B", "C", "D"}:
                raise QuizServiceError("Quiz answers must be A, B, C, or D.")
            normalized_answers[index] = selected

        for idx, q in enumerate(questions):
            selected = normalized_answers.get(idx, "") or "NONE"
            correct = str(q["correct_answer"]).strip().upper()
            is_correct = selected == correct
            if is_correct:
                correct_count += 1

            answer_records.append(
                {
                    "question_id": idx,
                    "selected_answer": selected,
                    "correct_answer": correct,
                    "is_correct": is_correct,
                }
            )
            detailed_review.append(
                {
                    "question_index": idx,
                    "question": q["question"],
                    "options": q["options"],
                    "selected_answer": selected,
                    "correct_answer": correct,
                    "is_correct": is_correct,
                    "explanation": q["explanation"],
                    "difficulty": q.get("difficulty", "Medium"),
                    "raw_question": q,
                }
            )

        wrong_count = total - correct_count
        score_pct = round((correct_count / total) * 100.0, 2)
        passed = score_pct >= PASS_SCORE_PERCENTAGE

        result_id = self.db.save_quiz_result(
            quiz_id=quiz_id,
            total_questions=total,
            correct_answers=correct_count,
            wrong_answers=wrong_count,
            score_percentage=score_pct,
            answer_records=answer_records,
        )

        return {
            "result_id": result_id,
            "quiz_id": quiz_id,
            "total_questions": total,
            "correct_answers": correct_count,
            "wrong_answers": wrong_count,
            "score_percentage": score_pct,
            "passed": passed,
            "review": detailed_review,
        }
