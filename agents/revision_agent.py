"""Revision Agent — SM-2 scheduling and revision queue management."""
from typing import List
from datetime import datetime, timedelta

from models import LearnerProfile, RevisionItem, QuizResult
from sm2 import update_revision_item, get_overdue_revisions


def update_revision_queue(profile: LearnerProfile, quiz_result: QuizResult) -> LearnerProfile:
    """Insert or update the SM-2 entry for the quizzed topic."""
    topic = quiz_result.topic
    existing = next((item for item in profile.revision_queue if item.topic == topic), None)

    if existing:
        updated = update_revision_item(existing, quiz_result.score)
        profile.revision_queue = [
            updated if item.topic == topic else item
            for item in profile.revision_queue
        ]
    else:
        seed = RevisionItem(
            topic=topic,
            next_review=datetime.now().date().isoformat(),
        )
        updated = update_revision_item(seed, quiz_result.score)
        profile.revision_queue.append(updated)

    return profile


def get_today_revisions(profile: LearnerProfile) -> List[RevisionItem]:
    """Return all topics due for review today or overdue."""
    return get_overdue_revisions(profile.revision_queue)


def get_revision_schedule(profile: LearnerProfile) -> List[dict]:
    """Return full revision schedule sorted by next_review date."""
    schedule = [
        {
            "topic": item.topic,
            "next_review": item.next_review,
            "interval_days": item.interval,
            "ease_factor": round(item.ease_factor, 2),
            "repetitions": item.repetitions,
            "avg_quality": (
                round(sum(item.quality_history) / len(item.quality_history), 1)
                if item.quality_history else 0.0
            ),
        }
        for item in profile.revision_queue
    ]
    schedule.sort(key=lambda x: x["next_review"])
    return schedule