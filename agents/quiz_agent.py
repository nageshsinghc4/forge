"""Quiz Agent — generates adaptive questions and evaluates answers."""
import json
from typing import List
from datetime import datetime

from langchain_core.messages import SystemMessage, HumanMessage

from models import LearnerProfile, QuizQuestion, QuizResult
from agents.llm_client import get_llm

_SYSTEM = """You are an expert adaptive quiz generator for personalized learning.
Generate questions that test both understanding and real-world application.
Always respond with valid JSON only."""

_DIFFICULTY_LABEL = {1: "beginner", 2: "basic", 3: "intermediate", 4: "advanced", 5: "expert"}


def infer_difficulty(topic: str, profile: LearnerProfile) -> int:
    """Infer quiz difficulty from past scores on this topic."""
    scores = [r.score for r in profile.quiz_history if r.topic == topic]
    if not scores:
        return 3
    avg = sum(scores) / len(scores)
    if avg > 0.85:
        return min(5, 4)
    if avg < 0.60:
        return max(1, 2)
    return 3


def generate_questions(topic: str, profile: LearnerProfile) -> List[QuizQuestion]:
    """Generate 10 adaptive questions for the given topic."""
    llm = get_llm(temperature=0.5)
    difficulty = infer_difficulty(topic, profile)

    prompt = f"""Generate exactly 10 quiz questions for topic: "{topic}"

Learner context:
- Goal: {profile.goal}
- Difficulty: {difficulty}/5 ({_DIFFICULTY_LABEL[difficulty]})
- Learning style: {profile.style}
- Known weak spots: {', '.join(profile.weak_spots[:5]) or 'none yet'}

Return a JSON array of exactly 10 questions:
[
  {{
    "question": "question text",
    "options": ["A) option1", "B) option2", "C) option3", "D) option4"],
    "correct_answer": "A) option1",
    "explanation": "clear explanation of why this is correct",
    "difficulty": {difficulty},
    "subtopic": "specific subtopic tested",
    "question_type": "multiple_choice"
  }}
]

Mix: 7 multiple-choice, 2 scenario-based (question_type="scenario"), 1 conceptual.
For scenario questions, still provide 4 options.
Make questions practical and test real understanding, not just memorization."""

    messages = [SystemMessage(content=_SYSTEM), HumanMessage(content=prompt)]
    resp = llm.invoke(messages)
    data = json.loads(_strip_fences(resp.content))

    questions: List[QuizQuestion] = []
    for q in data:
        questions.append(QuizQuestion(
            question=q.get("question", ""),
            options=q.get("options", []),
            correct_answer=q.get("correct_answer", ""),
            explanation=q.get("explanation", ""),
            difficulty=int(q.get("difficulty", difficulty)),
            subtopic=q.get("subtopic", ""),
            question_type=q.get("question_type", "multiple_choice"),
        ))
    return questions


def evaluate_quiz(topic: str, questions: List[QuizQuestion], answers: dict) -> QuizResult:
    """Score a completed quiz. answers = {str(idx): selected_option_text}"""
    correct = 0
    weak: List[str] = []
    strong: List[str] = []

    for i, q in enumerate(questions):
        selected = answers.get(str(i), "").strip().lower()
        expected = q.correct_answer.strip().lower()
        is_open_ended = q.question_type in ("conceptual", "open_ended", "short_answer") or not q.options
        is_correct = (
            selected == expected
            or (len(selected) > 0 and len(expected) > 0 and selected[0] == expected[0])
            or (is_open_ended and len(selected) > 10)
        )
        if is_correct:
            correct += 1
            if q.subtopic and q.subtopic not in strong:
                strong.append(q.subtopic)
        else:
            if q.subtopic and q.subtopic not in weak:
                weak.append(q.subtopic)

    score = correct / len(questions) if questions else 0.0
    return QuizResult(
        topic=topic,
        score=round(score, 3),
        questions_attempted=len(questions),
        correct_answers=correct,
        weak_subtopics=weak,
        strong_subtopics=strong,
        timestamp=datetime.now().isoformat(),
    )


def _strip_fences(text: str) -> str:
    text = text.strip()
    if "```json" in text:
        text = text.split("```json")[1].split("```")[0]
    elif "```" in text:
        text = text.split("```")[1].split("```")[0]
    return text.strip()
