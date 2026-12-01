"""SQLite + FTS5 9-tier persistent memory store with provenance and secret redaction."""

from __future__ import annotations

import json
import re
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from contracts.v1 import redact_secrets

MEMORY_TIERS: tuple[str, ...] = (
    "working",
    "session",
    "episodic",
    "semantic",
    "procedural",
    "preference",
    "project",
    "hardware",
    "evidence",
)

_TOKEN_RE = re.compile(r"[A-Za-z0-9_./:-]+")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _escape_like(term: str) -> str:
    return term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _normalize_tags(
    tags: Iterable[str] | str | None,
    extra_literals: Iterable[str] = (),
) -> list[str]:
    if tags is None:
        raw_items: list[str] = []
    elif isinstance(tags, str):
        raw_items = [part.strip() for part in tags.split(",") if part.strip()]
    else:
        raw_items = [str(part).strip() for part in tags if str(part).strip()]

    cleaned: list[str] = []
    seen: set[str] = set()
    for item in raw_items:
        safe_item = redact_secrets(item, extra_literals=extra_literals).strip()
        if safe_item and safe_item not in seen:
            seen.add(safe_item)
            cleaned.append(safe_item)
    return cleaned


def _redact_metadata(
    metadata: dict[str, Any] | None,
    extra_literals: Iterable[str] = (),
) -> dict[str, Any]:
    if not metadata:
        return {}
    raw_json = json.dumps(metadata, ensure_ascii=False)
    safe_json = redact_secrets(raw_json, extra_literals=extra_literals)
    parsed = json.loads(safe_json)
    return parsed if isinstance(parsed, dict) else {}


def _build_fts_query(query: str) -> str:
    tokens = [tok for tok in _TOKEN_RE.findall(query) if tok]
    if not tokens:
        return ""
    return " ".join('"' + tok.replace('"', '""') + '"' for tok in tokens)


class MemoryStore:
    """Thread-safe SQLite + FTS5 persistent 9-tier memory store."""

    def __init__(self, db_path: str | Path) -> None:
        raw_path = str(db_path)
        self.is_in_memory = raw_path == ":memory:"
        self.db_path = Path(db_path) if not self.is_in_memory else Path(":memory:")
        if not self.is_in_memory:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(raw_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        tiers_sql = ", ".join(f"'{tier}'" for tier in MEMORY_TIERS)
        with self._lock:
            cur = self._conn.cursor()
            if not self.is_in_memory:
                cur.execute("PRAGMA journal_mode=WAL;")
                cur.execute("PRAGMA synchronous=NORMAL;")
            cur.executescript(
                f"""
                CREATE TABLE IF NOT EXISTS memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    memory_id TEXT UNIQUE NOT NULL,
                    tier TEXT NOT NULL CHECK (tier IN ({tiers_sql})),
                    content TEXT NOT NULL,
                    tags_json TEXT NOT NULL,
                    tags_text TEXT NOT NULL,
                    source TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    confidence REAL NOT NULL CHECK (confidence >= 0.0 AND confidence <= 1.0),
                    metadata_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_memories_tier_id
                    ON memories (tier, id DESC);
                CREATE INDEX IF NOT EXISTS idx_memories_session_id
                    ON memories (session_id, id DESC);

                CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
                    memory_id UNINDEXED,
                    tier UNINDEXED,
                    content,
                    tags_text
                );
                """
            )
            self._conn.commit()

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        with self._lock:
            self._conn.close()

    def __enter__(self) -> MemoryStore:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    @staticmethod
    def _validate_tier(tier: str) -> str:
        if tier not in MEMORY_TIERS:
            raise ValueError(f"Invalid memory tier {tier!r}; expected one of {MEMORY_TIERS}")
        return tier

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["memory_id"],
            "memory_id": row["memory_id"],
            "tier": row["tier"],
            "content": row["content"],
            "tags": json.loads(row["tags_json"]),
            "source": row["source"],
            "session_id": row["session_id"],
            "confidence": float(row["confidence"]),
            "metadata": json.loads(row["metadata_json"]),
            "created_at": row["created_at"],
        }

    def put(
        self,
        tier: str,
        content: str,
        tags: Iterable[str] | str | None = None,
        source: str = "agent",
        session_id: str = "",
        confidence: float = 1.0,
        metadata: dict[str, Any] | None = None,
        extra_literals: Iterable[str] = (),
        created_at: str | None = None,
    ) -> dict[str, Any]:
        """Persist a memory entry after validating tier/confidence and redacting secrets."""
        self._validate_tier(tier)
        if not isinstance(content, str) or not content.strip():
            raise ValueError("Memory content must be a non-empty string")
        conf = float(confidence)
        if not (0.0 <= conf <= 1.0):
            raise ValueError(f"Confidence must be in [0.0, 1.0], got {confidence!r}")

        literals = tuple(str(x) for x in extra_literals if x)
        redacted_content = redact_secrets(content, extra_literals=literals)
        clean_tags = _normalize_tags(tags, extra_literals=literals)
        tags_json = json.dumps(clean_tags, ensure_ascii=False)
        tags_text = " ".join(clean_tags)
        redacted_source = redact_secrets(str(source or "agent"), extra_literals=literals)
        redacted_session = redact_secrets(str(session_id or ""), extra_literals=literals)
        clean_metadata = _redact_metadata(metadata, extra_literals=literals)
        metadata_json = json.dumps(clean_metadata, ensure_ascii=False)
        ts = created_at or _utc_now_iso()
        memory_id = f"mem-{uuid.uuid4().hex[:16]}"

        with self._lock:
            self._conn.execute(
                """
                INSERT INTO memories (
                    memory_id, tier, content, tags_json, tags_text,
                    source, session_id, confidence, metadata_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    memory_id,
                    tier,
                    redacted_content,
                    tags_json,
                    tags_text,
                    redacted_source,
                    redacted_session,
                    conf,
                    metadata_json,
                    ts,
                ),
            )
            self._conn.execute(
                """
                INSERT INTO memories_fts (memory_id, tier, content, tags_text)
                VALUES (?, ?, ?, ?)
                """,
                (memory_id, tier, redacted_content, tags_text),
            )
            self._conn.commit()

        return {
            "id": memory_id,
            "memory_id": memory_id,
            "tier": tier,
            "content": redacted_content,
            "tags": clean_tags,
            "source": redacted_source,
            "session_id": redacted_session,
            "confidence": conf,
            "metadata": clean_metadata,
            "created_at": ts,
        }

    def search(
        self,
        query: str,
        tier: str | None = None,
        limit: int = 10,
        session_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Search memories with SQLite FTS5 and fall back to LIKE matching."""
        if tier is not None:
            self._validate_tier(tier)
        if not isinstance(query, str) or not query.strip():
            return []

        capped_limit = max(1, int(limit))
        fts_query = _build_fts_query(query)
        results: list[dict[str, Any]] = []
        seen_ids: set[str] = set()

        with self._lock:
            if fts_query:
                filters = ["memories_fts MATCH ?"]
                params: list[Any] = [fts_query]
                if tier is not None:
                    filters.append("m.tier = ?")
                    params.append(tier)
                if session_id is not None:
                    filters.append("m.session_id = ?")
                    params.append(session_id)
                params.append(capped_limit)
                sql = (
                    "SELECT m.* FROM memories_fts "
                    "JOIN memories m ON m.memory_id = memories_fts.memory_id "
                    f"WHERE {' AND '.join(filters)} "
                    "ORDER BY bm25(memories_fts), m.id DESC "
                    "LIMIT ?"
                )
                try:
                    rows = self._conn.execute(sql, params).fetchall()
                    for row in rows:
                        rec = self._row_to_record(row)
                        results.append(rec)
                        seen_ids.add(rec["memory_id"])
                except sqlite3.OperationalError:
                    results = []

            if len(results) < capped_limit:
                like_pattern = f"%{_escape_like(query.strip())}%"
                filters = ["(content LIKE ? ESCAPE '\\' OR tags_text LIKE ? ESCAPE '\\')"]
                params = [like_pattern, like_pattern]
                if tier is not None:
                    filters.append("tier = ?")
                    params.append(tier)
                if session_id is not None:
                    filters.append("session_id = ?")
                    params.append(session_id)
                params.append(capped_limit)
                like_sql = (
                    "SELECT * FROM memories "
                    f"WHERE {' AND '.join(filters)} "
                    "ORDER BY id DESC LIMIT ?"
                )
                like_rows = self._conn.execute(like_sql, params).fetchall()
                for row in like_rows:
                    mid = row["memory_id"]
                    if mid in seen_ids:
                        continue
                    results.append(self._row_to_record(row))
                    seen_ids.add(mid)
                    if len(results) >= capped_limit:
                        break

        return results[:capped_limit]

    def recent(
        self,
        tier: str | None = None,
        limit: int = 20,
        session_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Return the most recent memory entries, optionally filtered by tier or session."""
        if tier is not None:
            self._validate_tier(tier)
        capped_limit = max(1, int(limit))
        filters: list[str] = []
        params: list[Any] = []
        if tier is not None:
            filters.append("tier = ?")
            params.append(tier)
        if session_id is not None:
            filters.append("session_id = ?")
            params.append(session_id)
        where_clause = f"WHERE {' AND '.join(filters)}" if filters else ""
        params.append(capped_limit)

        with self._lock:
            rows = self._conn.execute(
                f"SELECT * FROM memories {where_clause} ORDER BY id DESC LIMIT ?",
                params,
            ).fetchall()
        return [self._row_to_record(row) for row in rows]

    def delete(self, memory_id: str) -> bool:
        """Delete a memory entry by memory_id."""
        with self._lock:
            cur = self._conn.execute("DELETE FROM memories WHERE memory_id = ?", (memory_id,))
            self._conn.execute("DELETE FROM memories_fts WHERE memory_id = ?", (memory_id,))
            self._conn.commit()
            return cur.rowcount > 0

    def stats(self) -> dict[str, Any]:
        """Return aggregate counts per tier and timestamps across the memory store."""
        tier_counts: dict[str, int] = {tier: 0 for tier in MEMORY_TIERS}
        with self._lock:
            rows = self._conn.execute(
                "SELECT tier, COUNT(*) AS cnt FROM memories GROUP BY tier"
            ).fetchall()
            for row in rows:
                tier_counts[row["tier"]] = int(row["cnt"])
            bounds = self._conn.execute(
                "SELECT COUNT(*) AS total, MIN(created_at) AS oldest, MAX(created_at) AS newest FROM memories"
            ).fetchone()
        return {
            "db_path": ":memory:" if self.is_in_memory else str(self.db_path),
            "total": int(bounds["total"]) if bounds else 0,
            "tiers": tier_counts,
            "oldest_created_at": bounds["oldest"] if bounds else None,
            "newest_created_at": bounds["newest"] if bounds else None,
        }
