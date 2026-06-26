"""SM-2 spaced repetition algorithm."""
from datetime import datetime, timedelta


def next_review_interval(ease_factor: float, interval: int, quality: int) -> int:
    """Compute days until next review using SM-2."""
    if quality < 3:
        return 1
    if interval == 0:
        return 1
    if interval == 1:
        return 6
    return round(interval * ease_factor)


def update_ease_factor(ef: float, quality: int) -> float:
    """Update ease factor. quality is 0-5."""
    new_ef = ef + 0.1 - (5 - quality) * (0.08 + (5 - quality) * 0.02)
    return max(1.3, new_ef)


def score_to_quality(score: float) -> int:
    """Convert quiz score (0–1) to SM-2 quality (0–5)."""
    if score >= 0.95:
        return 5
    if score >= 0.85:
        return 4
    if score >= 0.70:
        return 3
    if score >= 0.50:
        return 2
    if score >= 0.30:
        return 1
    return 0


def update_revision_item(item, score: float):
    """Return updated RevisionItem after a quiz score."""
    from models import RevisionItem
    quality = score_to_quality(score)
    new_ef = update_ease_factor(item.ease_factor, quality)
    new_interval = next_review_interval(item.ease_factor, item.interval, quality)
    next_review_date = (datetime.now() + timedelta(days=new_interval)).date().isoformat()
    return RevisionItem(
        topic=item.topic,
        ease_factor=new_ef,
        interval=new_interval,
        repetitions=item.repetitions + 1,
        next_review=next_review_date,
        quality_history=item.quality_history + [quality],
        last_reviewed=datetime.now().isoformat()
    )


def get_overdue_revisions(revision_queue: list) -> list:
    """Return items whose next_review date is today or earlier."""
    today = datetime.now().date().isoformat()
    return [item for item in revision_queue if item.next_review and item.next_review <= today]
