"""Scenario Agent — generates corporate crisis case studies for applied learning."""
import json

from langchain_core.messages import SystemMessage, HumanMessage

from models import LearnerProfile
from agents.llm_client import get_llm

_SYSTEM = "You are a business school case study writer. Return valid JSON only."


def generate_scenario(topic: str, profile: LearnerProfile) -> dict:
    """Generate a realistic corporate crisis scenario requiring topic knowledge."""
    llm = get_llm(temperature=0.65)
    prompt = f"""Create a corporate crisis case study that requires applying: "{topic}"
Learner goal: {profile.goal}

Requirements:
- Fictional but realistic company + industry directly relevant to {topic}
- A specific crisis with significant financial, regulatory, or reputational stakes
- Enough ambiguity to make the right decision non-obvious
- Decision must require {topic} knowledge — not just common sense

Return JSON:
{{
  "title": "Compelling case study title",
  "company": "Company name — industry and brief context (1 sentence)",
  "crisis": "Detailed crisis description (3-4 sentences, include specific numbers/stakes)",
  "challenge": "Exact task for the user: what must they decide or recommend? (1-2 sentences)",
  "hints": ["Key concept to apply", "Framework or method relevant here", "Common mistake to avoid"],
  "ideal_approach": "Expert-level ideal response outline (2-3 sentences, no spoilers of the answer)"
}}"""

    try:
        resp = llm.invoke([SystemMessage(content=_SYSTEM), HumanMessage(content=prompt)])
        return json.loads(_strip_fences(resp.content))
    except Exception as e:
        print(f"[ScenarioAgent] generate error: {e}")
        return {}


def evaluate_scenario_response(scenario: dict, user_response: str, topic: str) -> dict:
    """Score and coach the user's response to a scenario challenge."""
    llm = get_llm(temperature=0.4)
    prompt = f"""Evaluate this learner's response to a {topic} scenario.

Scenario: {scenario.get('crisis', '')}
Challenge: {scenario.get('challenge', '')}
Ideal approach: {scenario.get('ideal_approach', '')}
Learner's response: {user_response}

Scoring rubric:
- 0.9-1.0: Addresses all key aspects, uses correct frameworks, shows nuance
- 0.7-0.89: Covers main points, minor gaps in depth or framework application
- 0.5-0.69: Partial — identifies the problem but response is incomplete
- 0.0-0.49: Missing core concepts or fundamentally wrong approach

Return JSON:
{{
  "score": 0.0-1.0,
  "verdict": "Excellent|Good|Partial|Needs Work",
  "strengths": "1-2 sentences on what the learner got right",
  "gaps": "1-2 sentences on what was missing (empty string if none)",
  "coach_note": "Personalized 2-sentence coaching message referencing their specific answer",
  "follow_up_challenge": "A harder follow-up question that adds a twist or new constraint"
}}"""

    try:
        resp = llm.invoke([SystemMessage(content=_SYSTEM), HumanMessage(content=prompt)])
        return json.loads(_strip_fences(resp.content))
    except Exception as e:
        print(f"[ScenarioAgent] evaluate error: {e}")
        return {
            "score": 0.5, "verdict": "Good",
            "strengths": "You provided a thoughtful initial response.",
            "gaps": "", "coach_note": "Keep refining your analytical approach.",
            "follow_up_challenge": "How would your strategy change if the company had limited budget?",
        }


def _strip_fences(text: str) -> str:
    text = text.strip()
    if "```json" in text:
        text = text.split("```json")[1].split("```")[0]
    elif "```" in text:
        text = text.split("```")[1].split("```")[0]
    return text.strip()
