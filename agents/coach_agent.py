"""Coach Agent — LangGraph orchestrator that coordinates all sub-agents."""
import json
from typing import TypedDict, Annotated, List, Optional
from datetime import datetime

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

from models import LearnerProfile, QuizResult, Resource, QuizQuestion
from database import save_profile
from agents.llm_client import get_llm
from agents.plan_agent import build_curriculum, get_next_topic
from agents.resource_agent import search_resources
from agents.quiz_agent import generate_questions
from agents.performance_agent import analyze_performance
from agents.revision_agent import update_revision_queue, get_today_revisions
from sm2 import get_overdue_revisions


_COACH_SYSTEM = """You are a personalized learning coach with full context about your learner.

Your style: warm, direct, data-driven. You reference specific scores and patterns.
You never give generic advice — every response is tailored to this learner's history.
Coach behaviour vs tutor: you decide what to study next, you detect why they struggle,
you proactively flag when they're falling behind."""


# ─── LangGraph state ──────────────────────────────────────────────────────────

class CoachState(TypedDict):
    messages: Annotated[List, add_messages]
    learner_profile: dict
    session_context: dict
    action: str       # "start_session" | "end_session" | "chat"
    error: Optional[str]


# ─── Graph nodes ──────────────────────────────────────────────────────────────

def _assess_node(state: CoachState) -> CoachState:
    """Decide what type of session to run and which topic."""
    profile = LearnerProfile.model_validate(state["learner_profile"])
    ctx = dict(state.get("session_context", {}))

    overdue = get_overdue_revisions(profile.revision_queue)

    if overdue:
        ctx["session_type"] = "revision"
        ctx["topic"] = overdue[0].topic
        ctx["overdue_count"] = len(overdue)
    elif not profile.curriculum:
        ctx["session_type"] = "build_plan"
        ctx["topic"] = ""
    else:
        next_t = get_next_topic(profile)
        ctx["session_type"] = "new_topic"
        ctx["topic"] = next_t

    return {**state, "session_context": ctx}


def _resources_node(state: CoachState) -> CoachState:
    """Fetch resources for the current topic."""
    profile = LearnerProfile.model_validate(state["learner_profile"])
    ctx = dict(state["session_context"])
    topic = ctx.get("topic", "")

    if topic:
        resources = search_resources(topic, profile)
        ctx["resources"] = [r.model_dump() for r in resources]
    else:
        ctx["resources"] = []

    return {**state, "session_context": ctx}


def _quiz_node(state: CoachState) -> CoachState:
    """Generate quiz questions for the current topic."""
    profile = LearnerProfile.model_validate(state["learner_profile"])
    ctx = dict(state["session_context"])
    topic = ctx.get("topic", "")

    if topic:
        questions = generate_questions(topic, profile)
        ctx["questions"] = [q.model_dump() for q in questions]
    else:
        ctx["questions"] = []

    return {**state, "session_context": ctx}


def _analyze_node(state: CoachState) -> CoachState:
    """After quiz: update profile, SM-2 queue, generate coach message."""
    profile = LearnerProfile.model_validate(state["learner_profile"])
    ctx = dict(state["session_context"])

    qr_data = ctx.get("quiz_result")
    if not qr_data:
        return state

    quiz_result = QuizResult.model_validate(qr_data)
    topic = quiz_result.topic

    # SM-2 update
    profile = update_revision_queue(profile, quiz_result)

    # Confidence update
    profile.prior_knowledge[topic] = quiz_result.score

    # Strengths / weak spots
    if quiz_result.score >= 0.80:
        if topic not in profile.strengths:
            profile.strengths.append(topic)
        profile.weak_spots = [w for w in profile.weak_spots if w != topic]
    elif quiz_result.score < 0.60:
        if topic not in profile.weak_spots:
            profile.weak_spots.append(topic)
        profile.strengths = [s for s in profile.strengths if s != topic]

    # Record quiz in history
    profile.quiz_history.append(quiz_result)

    # Accumulate study time
    profile.total_hours += quiz_result.time_spent / 60

    # Mark completed
    if quiz_result.score >= 0.70 and topic not in profile.completed_topics:
        profile.completed_topics.append(topic)

    # Streak
    today = datetime.now().date().isoformat()
    if profile.last_session_date:
        from datetime import date
        last = date.fromisoformat(profile.last_session_date[:10])
        delta = (date.today() - last).days
        if delta == 1:
            profile.streak_days += 1
        elif delta > 1:
            profile.streak_days = 1
    else:
        profile.streak_days = 1

    profile.last_session_date = datetime.now().isoformat()
    profile.session_count += 1

    # Performance analysis
    analysis = analyze_performance(profile)
    ctx["performance_analysis"] = analysis

    # Coach message
    ctx["coach_message"] = _build_coach_message(profile, quiz_result, analysis)

    # Next session hint
    next_t = get_next_topic(profile)
    ctx["next_topic"] = next_t

    # Persist
    save_profile(profile)

    return {
        **state,
        "learner_profile": profile.model_dump(),
        "session_context": ctx,
    }


def _build_coach_message(
    profile: LearnerProfile,
    quiz_result: QuizResult,
    analysis: dict,
) -> str:
    llm = get_llm(temperature=0.7)
    score_pct = int(quiz_result.score * 100)
    next_t = get_next_topic(profile)

    prompt = f"""Write a personalized coach message for {profile.name}.

Data:
- Score: {score_pct}% on "{quiz_result.topic}"
- Weak subtopics: {quiz_result.weak_subtopics[:3]}
- Overall progress: {len(profile.completed_topics)}/{len(profile.curriculum)} topics
- Streak: {profile.streak_days} day(s)
- Insight: {analysis.get('insights', '')}
- Next topic: {next_t}

Rules:
- Score < 60%: acknowledge struggle honestly, suggest a concrete fix
- Score 60-85%: acknowledge progress, name the specific weakness
- Score > 85%: celebrate clearly, set up the next challenge
- Always be specific (use numbers), never generic
- 2-3 sentences max"""

    try:
        resp = llm.invoke([HumanMessage(content=prompt)])
        return resp.content.strip()
    except Exception:
        return f"Score: {score_pct}% on {quiz_result.topic}. " + (
            "Keep pushing — review the weak areas before your next session."
            if score_pct < 70 else "Great work! Keep the momentum going."
        )


# ─── Graph assembly ───────────────────────────────────────────────────────────

def _build_session_graph() -> any:
    g = StateGraph(CoachState)
    g.add_node("assess", _assess_node)
    g.add_node("resources", _resources_node)
    g.add_node("quiz", _quiz_node)
    g.add_edge(START, "assess")
    g.add_edge("assess", "resources")
    g.add_edge("resources", "quiz")
    g.add_edge("quiz", END)
    return g.compile()


def _build_analyze_graph() -> any:
    g = StateGraph(CoachState)
    g.add_node("analyze", _analyze_node)
    g.add_edge(START, "analyze")
    g.add_edge("analyze", END)
    return g.compile()


# ─── Public API ───────────────────────────────────────────────────────────────

def start_session(profile: LearnerProfile) -> tuple[LearnerProfile, dict]:
    """Prepare a session: decide topic, fetch resources, generate quiz."""
    graph = _build_session_graph()
    result = graph.invoke({
        "messages": [],
        "learner_profile": profile.model_dump(),
        "session_context": {},
        "action": "start_session",
        "error": None,
    })
    updated_profile = LearnerProfile.model_validate(result["learner_profile"])
    return updated_profile, result["session_context"]


def end_session(
    profile: LearnerProfile,
    session_ctx: dict,
    quiz_result: QuizResult,
) -> tuple[LearnerProfile, dict]:
    """Analyse results, update profile, schedule revision."""
    session_ctx = dict(session_ctx)
    session_ctx["quiz_result"] = quiz_result.model_dump()

    graph = _build_analyze_graph()
    result = graph.invoke({
        "messages": [],
        "learner_profile": profile.model_dump(),
        "session_context": session_ctx,
        "action": "end_session",
        "error": None,
    })
    updated_profile = LearnerProfile.model_validate(result["learner_profile"])
    return updated_profile, result["session_context"]


def chat_with_coach(
    profile: LearnerProfile,
    message: str,
    history: list,
) -> str:
    """Conversational coach chat with full learner context."""
    llm = get_llm(temperature=0.7)
    analysis = analyze_performance(profile)
    overdue = get_overdue_revisions(profile.revision_queue)

    completion_pct = (
        int(len(profile.completed_topics) / max(len(profile.curriculum), 1) * 100)
    )

    system_content = f"""{_COACH_SYSTEM}

LEARNER PROFILE:
- Name: {profile.name}
- Goal: {profile.goal}
- Deadline: {profile.deadline}
- Progress: {len(profile.completed_topics)}/{len(profile.curriculum)} topics ({completion_pct}%)
- Streak: {profile.streak_days} day(s)
- Total study time: {profile.total_hours:.1f} hours
- Strengths: {', '.join(profile.strengths[:5]) or 'building...'}
- Weak spots: {', '.join(profile.weak_spots[:5]) or 'none yet'}
- Overdue revisions: {len(overdue)}
- Latest insight: {analysis.get('insights', 'Keep studying!')}
- Recommendation: {analysis.get('recommendation', '')}"""

    msgs = [SystemMessage(content=system_content)]
    for h in history[-12:]:
        if h["role"] == "user":
            msgs.append(HumanMessage(content=h["content"]))
        else:
            msgs.append(AIMessage(content=h["content"]))
    msgs.append(HumanMessage(content=message))

    resp = llm.invoke(msgs)
    return resp.content.strip()


def socratic_chat(profile: LearnerProfile, topic: str, history: list) -> str:
    """Socratic mode: AI asks probing questions instead of giving direct answers."""
    llm = get_llm(temperature=0.7)

    history_text = "\n".join(
        f"{'Learner' if m['role'] == 'user' else 'Coach'}: {m['content']}"
        for m in history[-10:]
    )
    is_start = not history_text

    system = f"""You are a Socratic learning coach helping someone master: {topic}
Goal of this learner: {profile.goal}

RULES — follow strictly:
1. NEVER give direct answers or explanations unprompted
2. Ask EXACTLY ONE focused question per turn
3. If the learner's answer is correct: acknowledge in 3-5 words then ask a deeper follow-up
4. If the answer is incomplete: don't correct it — ask a question that surfaces the gap
5. If the answer is wrong: ask "What makes you think that?" or challenge a key assumption
6. Each question should escalate in depth (turn 1: recall → turn 3: application → turn 5: synthesis)
7. After 7+ turns, offer a 3-bullet insight summary then ask if they want to continue"""

    if is_start:
        prompt = f"Generate the opening Socratic question for topic: {topic}. Make it thought-provoking but accessible."
    else:
        prompt = f"""Conversation so far:
{history_text}

Generate your next response: brief acknowledgment (if applicable) + one Socratic question."""

    try:
        resp = llm.invoke([SystemMessage(content=system), HumanMessage(content=prompt)])
        return resp.content.strip()
    except Exception:
        return f"Let's explore {topic}. In your own words — what is the single most important principle, and why does it matter?"