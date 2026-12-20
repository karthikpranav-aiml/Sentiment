"""SQLite persistence layer for MoodMirror messages and mood analytics."""

from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sqlite3
from typing import Iterator, Optional


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class Database:
    """Lightweight SQLite wrapper for chat history and sentiment tracking."""

    def __init__(self, db_path: str) -> None:
        self.db_path = db_path
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self.init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
                    content TEXT NOT NULL,
                    mirror_line TEXT,
                    polarity TEXT,
                    confidence REAL,
                    sentiment_score REAL,
                    emotion TEXT,
                    sarcasm_detected INTEGER NOT NULL DEFAULT 0,
                    crisis_triggered INTEGER NOT NULL DEFAULT 0,
                    tone_used TEXT,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(session_id) REFERENCES sessions(id)
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_messages_session_created ON messages(session_id, created_at)"
            )

    def ensure_session(self, session_id: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT OR IGNORE INTO sessions (id, created_at) VALUES (?, ?)",
                (session_id, _utc_now_iso()),
            )

    def save_message(
        self,
        session_id: str,
        role: str,
        content: str,
        mirror_line: Optional[str] = None,
        polarity: Optional[str] = None,
        confidence: Optional[float] = None,
        sentiment_score: Optional[float] = None,
        emotion: Optional[str] = None,
        sarcasm_detected: bool = False,
        crisis_triggered: bool = False,
        tone_used: Optional[str] = None,
        created_at: Optional[str] = None,
    ) -> tuple[int, str]:
        self.ensure_session(session_id)
        ts = created_at or _utc_now_iso()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO messages (
                    session_id, role, content, mirror_line, polarity, confidence,
                    sentiment_score, emotion, sarcasm_detected, crisis_triggered,
                    tone_used, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    role,
                    content,
                    mirror_line,
                    polarity,
                    confidence,
                    sentiment_score,
                    emotion,
                    int(sarcasm_detected),
                    int(crisis_triggered),
                    tone_used,
                    ts,
                ),
            )
            return int(cur.lastrowid), ts

    def get_history(self, session_id: str, limit: int = 100) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM messages
                WHERE session_id = ?
                ORDER BY id ASC
                LIMIT ?
                """,
                (session_id, limit),
            ).fetchall()
            return [self._row_to_dict(r) for r in rows]

    def get_recent_memory(self, session_id: str, limit: int = 10) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT role, content, emotion, polarity, created_at
                FROM messages
                WHERE session_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (session_id, limit),
            ).fetchall()
            return [dict(r) for r in reversed(rows)]

    def get_recent_user_sentiments(self, session_id: str, limit: int = 3) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT polarity, sentiment_score, emotion
                FROM messages
                WHERE session_id = ? AND role = 'user'
                ORDER BY id DESC
                LIMIT ?
                """,
                (session_id, limit),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_timeline(self, session_id: str) -> list[dict]:
        with self._connect() as conn:
            if session_id == "all":
                rows = conn.execute(
                    """
                    SELECT id, content, polarity, confidence, sentiment_score,
                           emotion, sarcasm_detected, created_at
                    FROM messages
                    WHERE role = 'user'
                    ORDER BY id ASC
                    """
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT id, content, polarity, confidence, sentiment_score,
                           emotion, sarcasm_detected, created_at
                    FROM messages
                    WHERE session_id = ? AND role = 'user'
                    ORDER BY id ASC
                    """,
                    (session_id,),
                ).fetchall()
            return [
                {
                    "id": r["id"],
                    "timestamp": r["created_at"],
                    "sentiment_score": float(r["sentiment_score"] or 0.0),
                    "polarity": r["polarity"] or "neutral",
                    "emotion": r["emotion"] or "neutral",
                    "confidence": float(r["confidence"] or 0.0),
                    "sarcasm_detected": bool(r["sarcasm_detected"]),
                    "snippet": (r["content"][:60] + "...") if len(r["content"]) > 60 else r["content"],
                }
                for r in rows
            ]

    def get_period_summary(self, period: str, days: int, session_id: Optional[str] = None) -> dict:
        cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
        with self._connect() as conn:
            if session_id and session_id != "all":
                rows = conn.execute(
                    """
                    SELECT polarity, sentiment_score, emotion, sarcasm_detected, crisis_triggered
                    FROM messages
                    WHERE role = 'user' AND session_id = ? AND created_at >= ?
                    """,
                    (session_id, cutoff),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT polarity, sentiment_score, emotion, sarcasm_detected, crisis_triggered
                    FROM messages
                    WHERE role = 'user' AND created_at >= ?
                    """,
                    (cutoff,),
                ).fetchall()

        if not rows:
            return {
                "period": period,
                "message_count": 0,
                "avg_sentiment_score": 0.0,
                "dominant_emotion": "neutral",
                "dominant_polarity": "neutral",
                "sarcasm_count": 0,
                "crisis_count": 0,
            }

        scores = [float(r["sentiment_score"] or 0.0) for r in rows]
        emotions = Counter(r["emotion"] or "neutral" for r in rows)
        polarities = Counter(r["polarity"] or "neutral" for r in rows)
        return {
            "period": period,
            "message_count": len(rows),
            "avg_sentiment_score": round(sum(scores) / len(scores), 3),
            "dominant_emotion": emotions.most_common(1)[0][0],
            "dominant_polarity": polarities.most_common(1)[0][0],
            "sarcasm_count": sum(int(r["sarcasm_detected"]) for r in rows),
            "crisis_count": sum(int(r["crisis_triggered"]) for r in rows),
        }

    def clear_session(self, session_id: str) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> dict:
        d = dict(row)
        d["sarcasm_detected"] = bool(d.get("sarcasm_detected", 0))
        d["crisis_triggered"] = bool(d.get("crisis_triggered", 0))
        return d
