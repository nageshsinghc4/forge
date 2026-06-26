from __future__ import annotations
from typing import Optional, Dict, List
from pydantic import BaseModel, Field
from datetime import datetime
import uuid


class QuizQuestion(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    question: str
    options: List[str] = []
    correct_answer: str
    explanation: str = ""
    difficulty: int = 3
    subtopic: str = ""
    question_type: str = "multiple_choice"


class QuizResult(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    topic: str
    score: float
    questions_attempted: int
    correct_answers: int
    weak_subtopics: List[str] = []
    strong_subtopics: List[str] = []
    time_spent: int = 0
    timestamp: str = Field(default_factory=lambda: datetime.now().isoformat())


class RevisionItem(BaseModel):
    topic: str
    ease_factor: float = 2.5
    interval: int = 0
    repetitions: int = 0
    next_review: str = ""
    quality_history: List[int] = []
    last_reviewed: Optional[str] = None


class Resource(BaseModel):
    title: str
    url: str
    type: str = "article"
    estimated_time: int = 10
    quality_score: float = 0.7
    style_tags: List[str] = []
    description: str = ""


class Topic(BaseModel):
    name: str
    module: str = ""
    description: str = ""
    dependencies: List[str] = []
    estimated_hours: float = 1.0
    priority: int = 5
    confidence: float = 0.0


class LearnerProfile(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    name: str
    goal: str
    deadline: str
    daily_time_budget: int = 60
    style: str = "Reading"
    pace: str = "Medium"
    prior_knowledge: Dict[str, float] = {}
    strengths: List[str] = []
    weak_spots: List[str] = []
    completed_topics: List[str] = []
    quiz_history: List[QuizResult] = []
    streak_days: int = 0
    total_hours: float = 0.0
    revision_queue: List[RevisionItem] = []
    next_session: str = ""
    last_session_date: str = ""
    curriculum: List[Topic] = []
    created_at: str = Field(default_factory=lambda: datetime.now().isoformat())
    used_resources: List[str] = []
    session_count: int = 0
    current_module: str = ""
