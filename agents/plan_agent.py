"""Plan Agent — breaks a learning goal into a structured curriculum."""
import json
from typing import List

from langchain_core.messages import SystemMessage, HumanMessage

from models import LearnerProfile, Topic
from agents.llm_client import get_llm

_SYSTEM = """You are an expert curriculum planner. Your task is to create a structured,
personalized learning curriculum from the learner's goal.

Rules:
- Break the goal into 4-6 logical modules, each with 3-5 topics
- Sequence topics by dependency (prerequisites first)
- Estimate time-to-competence per topic realistically
- Prioritize topics by impact on achieving the goal given the deadline
Always respond with valid JSON only — no prose, no markdown fences."""


def build_curriculum(profile: LearnerProfile) -> List[Topic]:
    """Generate a structured curriculum for the learner via LLM."""
    llm = get_llm(temperature=0.3)

    prior = json.dumps(profile.prior_knowledge, indent=2) if profile.prior_knowledge else "none specified"

    prompt = f"""Create a learning curriculum for:

Goal: {profile.goal}
Deadline: {profile.deadline}
Daily budget: {profile.daily_time_budget} minutes/day
Learning style: {profile.style}
Prior knowledge: {prior}

Return a JSON array (15-25 topics):
[
  {{
    "name": "topic name",
    "module": "module name",
    "description": "one-sentence description",
    "dependencies": ["prerequisite topic", ...],
    "estimated_hours": 2.0,
    "priority": 8
  }},
  ...
]

Modules should progress logically from fundamentals to advanced."""

    messages = [SystemMessage(content=_SYSTEM), HumanMessage(content=prompt)]
    response = llm.invoke(messages)
    content = _strip_fences(response.content)

    topics_data = json.loads(content)
    topics: List[Topic] = []
    for t in topics_data:
        topics.append(Topic(
            name=t.get("name", ""),
            module=t.get("module", ""),
            description=t.get("description", ""),
            dependencies=t.get("dependencies", []),
            estimated_hours=float(t.get("estimated_hours", 1.0)),
            priority=int(t.get("priority", 5)),
            confidence=profile.prior_knowledge.get(t.get("name", ""), 0.0),
        ))
    return topics


def get_next_topic(profile: LearnerProfile) -> str:
    """Return the name of the next topic to study."""
    if not profile.curriculum:
        return ""
    remaining = [t for t in profile.curriculum if t.name not in profile.completed_topics]
    if not remaining:
        return ""

    def deps_met(topic: Topic) -> bool:
        return all(dep in profile.completed_topics for dep in topic.dependencies)

    available = [t for t in remaining if deps_met(t)] or remaining
    available.sort(key=lambda t: (-t.priority, t.estimated_hours))
    return available[0].name


def _strip_fences(text: str) -> str:
    text = text.strip()
    if "```json" in text:
        text = text.split("```json")[1].split("```")[0]
    elif "```" in text:
        text = text.split("```")[1].split("```")[0]
    return text.strip()
