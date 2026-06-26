"""Performance Agent — analyses quiz history to surface patterns and insights."""
import json
from typing import Dict, List
from datetime import datetime, timedelta

from langchain_core.messages import SystemMessage, HumanMessage

from models import LearnerProfile, QuizResult
from agents.llm_client import get_llm


def analyze_performance(profile: LearnerProfile) -> Dict:
    """Full performance analysis — local stats + LLM narrative."""
    if not profile.quiz_history:
        return {
            "weak_spots": [],
            "plateaus": [],
            "strong_topics": [],
            "topic_averages": {},
            "velocity": {},
            "insights": "No quiz history yet. Complete your first session to unlock insights.",
            "recommendation": "Start your first learning session!",
        }

    topic_scores: Dict[str, List[float]] = {}
    for r in profile.quiz_history:
        topic_scores.setdefault(r.topic, []).append(r.score)

    weak_spots = [t for t, s in topic_scores.items() if sum(s) / len(s) < 0.60]
    strong_topics = [t for t, s in topic_scores.items() if sum(s) / len(s) >= 0.85]

    plateaus = []
    for topic, scores in topic_scores.items():
        if len(scores) >= 3 and max(scores[-3:]) - min(scores[-3:]) < 0.05:
            plateaus.append(topic)

    velocity = {}
    for topic, scores in topic_scores.items():
        n = next((i + 1 for i, s in enumerate(scores) if s >= 0.80), None)
        if n:
            velocity[topic] = n

    topic_averages = {t: round(sum(s) / len(s), 3) for t, s in topic_scores.items()}
    narrative = _llm_narrative(profile, topic_scores, weak_spots, plateaus)

    return {
        "weak_spots": weak_spots,
        "plateaus": plateaus,
        "strong_topics": strong_topics,
        "topic_averages": topic_averages,
        "velocity": velocity,
        "insights": narrative["analysis"],
        "recommendation": narrative["recommendation"],
    }


def _llm_narrative(
    profile: LearnerProfile,
    topic_scores: Dict,
    weak_spots: List,
    plateaus: List,
) -> Dict:
    llm = get_llm(temperature=0.4)
    recent = profile.quiz_history[-10:]
    history_json = json.dumps([
        {"topic": r.topic, "score": r.score, "weak": r.weak_subtopics, "ts": r.timestamp}
        for r in recent
    ], indent=2)

    prompt = f"""Analyze this learner's performance:

Learner: {profile.name}
Goal: {profile.goal}
Sessions completed: {len(profile.quiz_history)}
Weak topics: {weak_spots}
Plateaus detected: {plateaus}

Recent history:
{history_json}

Provide a JSON response:
{{"analysis": "2-3 sentence pattern analysis referencing specific data", "recommendation": "one specific actionable next step"}}"""

    try:
        resp = llm.invoke([
            SystemMessage(content="You are a learning performance analyst. Return JSON only."),
            HumanMessage(content=prompt),
        ])
        data = json.loads(_strip_fences(resp.content))
        return data
    except Exception:
        insight = (
            f"You've completed {len(profile.quiz_history)} sessions. "
            + (f"Focus extra time on {', '.join(weak_spots[:2])}." if weak_spots else "Keep up the momentum!")
        )
        return {"analysis": insight, "recommendation": "Continue with your next scheduled topic."}


def detect_knowledge_decay(profile: LearnerProfile) -> List[str]:
    """Topics the learner mastered but hasn't reviewed in 14+ days."""
    cutoff = (datetime.now() - timedelta(days=14)).isoformat()
    return [
        topic for topic in profile.strengths
        if not any(r.topic == topic and r.timestamp >= cutoff for r in profile.quiz_history)
    ]


def _strip_fences(text: str) -> str:
    text = text.strip()
    if "```json" in text:
        text = text.split("```json")[1].split("```")[0]
    elif "```" in text:
        text = text.split("```")[1].split("```")[0]
    return text.strip()
