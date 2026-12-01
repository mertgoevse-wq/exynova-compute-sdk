"""SQLite + FTS5 persistent session, checkpoint, and audit log storage."""

from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import Any

from contracts.v1 import redact_secrets

from .types import CanonicalMessage, new_id, utc_now_iso


class SessionStore:
    """Thread-safe SQLite + FTS5 storage for sessions, messages, checkpoints, and audit logs."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.executescript(
                """
                PRAGMA journal_mode=WAL;
                PRAGMA synchronous=NORMAL;

                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    workspace_root TEXT NOT NULL,
                    autonomy_mode TEXT NOT NULL,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    message_id TEXT UNIQUE NOT NULL,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    plain_text TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE VIRTUAL TABLE IF NOT EXISTS messages_fts USING fts5(
                    session_id UNINDEXED,
                    message_id UNINDEXED,
                    plain_text
                );

                CREATE TABLE IF NOT EXISTS checkpoints (
                    checkpoint_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    parent_checkpoint_id TEXT,
                    agent_state TEXT NOT NULL,
                    step_index INTEGER NOT NULL,
                    message_count INTEGER NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS audit_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    action TEXT NOT NULL,
                    detail_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def create_session(
        self,
        title: str,
        workspace_root: str,
        autonomy_mode: str = "hybrid",
        session_id: str | None = None,
    ) -> str:
        sid = session_id or new_id("sess")
        now = utc_now_iso()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO sessions (session_id, title, workspace_root, autonomy_mode, status, created_at, updated_at)
                VALUES (?, ?, ?, ?, 'active', ?, ?)
                """,
                (sid, redact_secrets(title), workspace_root, autonomy_mode, now, now),
            )
            self._conn.commit()
        return sid

    def list_sessions(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM sessions ORDER BY updated_at DESC LIMIT ?", (max(1, limit),)
            ).fetchall()
        return [dict(r) for r in rows]

    def get_session(self, session_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM sessions WHERE session_id = ?", (session_id,)
            ).fetchone()
        return dict(row) if row else None

    def update_session_status(self, session_id: str, status: str) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE sessions SET status = ?, updated_at = ? WHERE session_id = ?",
                (status, utc_now_iso(), session_id),
            )
            self._conn.commit()

    def append_message(self, msg: CanonicalMessage) -> None:
        contract = msg.to_contract_dict()
        payload_json = redact_secrets(json.dumps(contract, ensure_ascii=False))
        plain = redact_secrets(msg.plain_text())
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO messages (message_id, session_id, role, plain_text, payload_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (msg.message_id, msg.session_id, msg.role, plain, payload_json, msg.created_at),
            )
            self._conn.execute(
                "INSERT INTO messages_fts (session_id, message_id, plain_text) VALUES (?, ?, ?)",
                (msg.session_id, msg.message_id, plain),
            )
            self._conn.execute(
                "UPDATE sessions SET updated_at = ? WHERE session_id = ?",
                (utc_now_iso(), msg.session_id),
            )
            self._conn.commit()

    def load_messages(self, session_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT payload_json FROM messages WHERE session_id = ? ORDER BY id ASC",
                (session_id,),
            ).fetchall()
        return [json.loads(r["payload_json"]) for r in rows]

    def search_messages(self, query: str, limit: int = 10) -> list[dict[str, Any]]:
        safe_q = query.replace('"', '""').strip()
        if not safe_q:
            return []
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT session_id, message_id, plain_text
                FROM messages_fts
                WHERE messages_fts MATCH ?
                LIMIT ?
                """,
                (f'"{safe_q}"', max(1, limit)),
            ).fetchall()
        return [dict(r) for r in rows]

    def save_checkpoint(self, checkpoint: dict[str, Any]) -> str:
        cp_id = checkpoint["checkpoint_id"]
        sanitized_json = redact_secrets(json.dumps(checkpoint, ensure_ascii=False))
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO checkpoints
                (checkpoint_id, session_id, parent_checkpoint_id, agent_state, step_index, message_count, payload_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    cp_id,
                    checkpoint["session_id"],
                    checkpoint.get("parent_checkpoint_id"),
                    checkpoint["agent_state"],
                    int(checkpoint["step_index"]),
                    int(checkpoint["message_count"]),
                    sanitized_json,
                    checkpoint["created_at"],
                ),
            )
            self._conn.commit()
        return cp_id

    def load_latest_checkpoint(self, session_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT payload_json FROM checkpoints
                WHERE session_id = ?
                ORDER BY step_index DESC, created_at DESC
                LIMIT 1
                """,
                (session_id,),
            ).fetchone()
        return json.loads(row["payload_json"]) if row else None

    def log_audit(self, session_id: str, action: str, detail: dict[str, Any]) -> None:
        detail_json = redact_secrets(json.dumps(detail, ensure_ascii=False))
        with self._lock:
            self._conn.execute(
                "INSERT INTO audit_log (session_id, action, detail_json, created_at) VALUES (?, ?, ?, ?)",
                (session_id, action, detail_json, utc_now_iso()),
            )
            self._conn.commit()
