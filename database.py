import sqlite3
from pathlib import Path
from typing import Optional, List
from datetime import datetime

from models import LearnerProfile

DB_PATH = Path(__file__).parent / "learning_agent.db"


def init_db():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS learners (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            profile_json TEXT NOT NULL,
            created_at TEXT,
            updated_at TEXT
        )
    """)
    conn.commit()
    conn.close()


def save_profile(profile: LearnerProfile):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        INSERT OR REPLACE INTO learners (id, name, profile_json, created_at, updated_at)
        VALUES (?, ?, ?, ?, ?)
    """, (
        profile.id,
        profile.name,
        profile.model_dump_json(),
        profile.created_at,
        datetime.now().isoformat()
    ))
    conn.commit()
    conn.close()


def load_profile(learner_id: str) -> Optional[LearnerProfile]:
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT profile_json FROM learners WHERE id = ?", (learner_id,))
    row = cursor.fetchone()
    conn.close()
    if row:
        return LearnerProfile.model_validate_json(row[0])
    return None


def list_learners() -> List[dict]:
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT id, name, created_at FROM learners ORDER BY created_at DESC")
    rows = cursor.fetchall()
    conn.close()
    return [{"id": r[0], "name": r[1], "created_at": r[2]} for r in rows]


def delete_profile(learner_id: str):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("DELETE FROM learners WHERE id = ?", (learner_id,))
    conn.commit()
    conn.close()
