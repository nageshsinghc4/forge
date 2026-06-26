"""Flashcard Agent — generates Anki-style spaced-repetition flashcards."""
import json
from typing import List

from langchain_core.messages import SystemMessage, HumanMessage

from models import LearnerProfile
from agents.llm_client import get_llm

_SYSTEM = "You are a flashcard expert. Return valid JSON only — no prose, no markdown fences."


def generate_flashcards(topic: str, profile: LearnerProfile, count: int = 8) -> List[dict]:
    """Generate spaced-repetition flashcards for the given topic."""
    llm = get_llm(temperature=0.4)
    prompt = f"""Generate exactly {count} spaced-repetition flashcards for: "{topic}"

Learner context: Goal={profile.goal}, Style={profile.style}

Mix:
- 3 definition cards (key terms / concepts)
- 2 comparison cards (X vs Y distinctions)
- 2 application cards (how/when to apply something)
- 1 example card (real-world illustration)

Return a JSON array only:
[
  {{
    "front": "concise question or term (max 15 words)",
    "back": "clear, complete answer (1-3 sentences)",
    "subtopic": "specific aspect",
    "type": "definition|comparison|application|example"
  }}
]"""

    try:
        resp = llm.invoke([SystemMessage(content=_SYSTEM), HumanMessage(content=prompt)])
        data = json.loads(_strip_fences(resp.content))
        return [d for d in data if d.get("front") and d.get("back")]
    except Exception as e:
        print(f"[FlashcardAgent] Error: {e}")
        return []


def _strip_fences(text: str) -> str:
    text = text.strip()
    if "```json" in text:
        text = text.split("```json")[1].split("```")[0]
    elif "```" in text:
        text = text.split("```")[1].split("```")[0]
    return text.strip()
