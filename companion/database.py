"""SQLite persistence layer for sessions, messages, actions, memories, and request logs."""

from __future__ import annotations

from contextlib import closing
from datetime import datetime, timezone
import logging
from pathlib import Path
import sqlite3
from typing import Any

logger = logging.getLogger(__name__)

VALID_ROLES = frozenset({"user", "assistant", "system"})
VALID_MESSAGE_STATUSES = frozenset({"complete", "interrupted", "discarded"})


def _utc_now() -> str:
    """Return the current UTC timestamp formatted as an ISO 8601 string."""
    return datetime.now(timezone.utc).isoformat()


def _validate_non_empty(value: str, field_name: str) -> str:
    """Validate that a string argument is non-empty and return it stripped."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string.")
    return value.strip()


class Database:
    """Synchronous SQLite wrapper managing companion persistence."""

    def __init__(self, db_path: str | Path) -> None:
        """Initialize the database path, create parent directories, and ensure schema."""
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()
        self._migrate()
        logger.info("Initialized SQLite database at %s", self.db_path)

    def _connect(self) -> sqlite3.Connection:
        """Open a new SQLite connection configured with WAL mode and foreign keys."""
        conn = sqlite3.connect(self.db_path, timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        return conn

    def _init_schema(self) -> None:
        """Create all tables and indexes if they do not already exist."""
        with closing(self._connect()) as conn:
            with conn:
                conn.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS sessions (
                        id TEXT PRIMARY KEY,
                        created_at TEXT NOT NULL,
                        pending_reminder_time TEXT NULL,
                        pending_reminder_at TEXT NULL
                    );

                    CREATE TABLE IF NOT EXISTS messages (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        session_id TEXT NOT NULL REFERENCES sessions(id),
                        role TEXT NOT NULL CHECK (role IN ('user', 'assistant', 'system')),
                        content TEXT NOT NULL,
                        status TEXT NOT NULL CHECK (status IN ('complete', 'interrupted', 'discarded')) DEFAULT 'complete',
                        request_id TEXT,
                        model_used TEXT,
                        created_at TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS actions (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        session_id TEXT NOT NULL REFERENCES sessions(id),
                        action_type TEXT NOT NULL,
                        payload_json TEXT NOT NULL,
                        idempotency_key TEXT UNIQUE NOT NULL,
                        version INTEGER NOT NULL,
                        status TEXT NOT NULL CHECK (status IN ('PENDING', 'EXECUTED', 'SUPERSEDED', 'CANCELLED', 'FAILED')),
                        supersedes_id INTEGER NULL,
                        request_id TEXT,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL,
                        executed_at TEXT NULL
                    );

                    CREATE TABLE IF NOT EXISTS memories (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        user_id TEXT NOT NULL,
                        mem_key TEXT NOT NULL,
                        value TEXT NOT NULL,
                        scope TEXT NOT NULL CHECK (scope IN ('session', 'persistent')),
                        version INTEGER NOT NULL,
                        is_active INTEGER NOT NULL DEFAULT 1,
                        embedding BLOB NULL,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL
                    );

                    CREATE TABLE IF NOT EXISTS request_log (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        request_id TEXT NOT NULL,
                        session_id TEXT NOT NULL,
                        seq INTEGER NOT NULL,
                        route TEXT NOT NULL,
                        model TEXT NOT NULL,
                        latency_ms REAL NOT NULL,
                        first_token_ms REAL NULL,
                        outcome TEXT NOT NULL,
                        error TEXT NULL,
                        created_at TEXT NOT NULL
                    );

                    CREATE INDEX IF NOT EXISTS idx_messages_session_id
                        ON messages(session_id);

                    CREATE INDEX IF NOT EXISTS idx_actions_session_status
                        ON actions(session_id, status);

                    CREATE INDEX IF NOT EXISTS idx_memories_user_key_active
                        ON memories(user_id, mem_key, is_active);

                    CREATE INDEX IF NOT EXISTS idx_memories_user_active
                        ON memories(user_id, is_active);
                    """
                )

    def _migrate(self) -> None:
        """Safely add any missing columns to existing tables using PRAGMA table_info."""
        migrations = (
            ("sessions", "latest_seq", "INTEGER NOT NULL DEFAULT 0"),
            ("actions", "execute_after", "TEXT NULL"),
            ("actions", "root_id", "INTEGER NULL"),
            ("memories", "supersedes_id", "INTEGER NULL"),
            ("memories", "source_session", "TEXT NULL"),
            ("memories", "source_request_id", "TEXT NULL"),
            ("request_log", "first_token_ms", "REAL NULL"),
            ("sessions", "pending_reminder_time", "TEXT NULL"),
            ("sessions", "pending_reminder_at", "TEXT NULL"),
        )
        with closing(self._connect()) as conn:
            with conn:
                for table, column, column_def in migrations:
                    cols = {
                        row["name"]
                        for row in conn.execute(f"PRAGMA table_info({table})").fetchall()
                    }
                    if column not in cols:
                        conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {column_def}")
                        logger.info("Migrated table %s: added column %s", table, column)
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_memories_user_active ON memories(user_id, is_active)"
                )

    def next_seq(self, session_id: str) -> int:
        """Atomically increment and return `sessions.latest_seq` for a session."""
        clean_id = _validate_non_empty(session_id, "session_id")
        with closing(self._connect()) as conn:
            with conn:
                row = conn.execute(
                    "UPDATE sessions SET latest_seq = latest_seq + 1 WHERE id = ? RETURNING latest_seq",
                    (clean_id,),
                ).fetchone()
                if row is None:
                    raise ValueError(f"Session {clean_id!r} does not exist.")
                return int(row["latest_seq"])

    def is_latest_seq(self, session_id: str, seq: int) -> bool:
        """Return True if `seq` matches the current `sessions.latest_seq` for a session."""
        clean_id = _validate_non_empty(session_id, "session_id")
        if not isinstance(seq, int):
            raise ValueError("seq must be an integer.")
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT latest_seq FROM sessions WHERE id = ? LIMIT 1",
                (clean_id,),
            ).fetchone()
            if row is None:
                raise ValueError(f"Session {clean_id!r} does not exist.")
            return int(row["latest_seq"]) == seq

    def create_session(self, session_id: str) -> None:
        """Create a new session record if it does not already exist."""
        clean_id = _validate_non_empty(session_id, "session_id")
        now = _utc_now()
        with closing(self._connect()) as conn:
            with conn:
                conn.execute(
                    "INSERT OR IGNORE INTO sessions (id, created_at) VALUES (?, ?)",
                    (clean_id, now),
                )
        logger.debug("Ensured session exists: %s", clean_id)

    def set_pending_reminder(
        self,
        session_id: str,
        time_str: str,
        created_at: str | None = None,
    ) -> None:
        """Persist a pending reminder clarification time and timestamp for `session_id`."""
        clean_id = _validate_non_empty(session_id, "session_id")
        clean_time = _validate_non_empty(time_str, "time_str")
        ts = created_at if created_at is not None else _utc_now()
        with closing(self._connect()) as conn:
            with conn:
                conn.execute(
                    "UPDATE sessions SET pending_reminder_time = ?, pending_reminder_at = ? WHERE id = ?",
                    (clean_time, ts, clean_id),
                )

    def get_pending_reminder(self, session_id: str) -> dict[str, str] | None:
        """Return `{time, created_at}` if a pending reminder clarification exists, else None."""
        clean_id = _validate_non_empty(session_id, "session_id")
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT pending_reminder_time, pending_reminder_at FROM sessions WHERE id = ? LIMIT 1",
                (clean_id,),
            ).fetchone()
        if row is None or not row["pending_reminder_time"] or not row["pending_reminder_at"]:
            return None
        return {
            "time": str(row["pending_reminder_time"]),
            "created_at": str(row["pending_reminder_at"]),
        }

    def clear_pending_reminder(self, session_id: str) -> None:
        """Clear any pending reminder clarification for `session_id`."""
        clean_id = _validate_non_empty(session_id, "session_id")
        with closing(self._connect()) as conn:
            with conn:
                conn.execute(
                    "UPDATE sessions SET pending_reminder_time = NULL, pending_reminder_at = NULL WHERE id = ?",
                    (clean_id,),
                )

    def session_exists(self, session_id: str) -> bool:
        """Return True if a session with the given ID exists."""
        clean_id = _validate_non_empty(session_id, "session_id")
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT 1 FROM sessions WHERE id = ? LIMIT 1",
                (clean_id,),
            ).fetchone()
        return row is not None

    def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
        status: str = "complete",
        request_id: str | None = None,
        model_used: str | None = None,
    ) -> int:
        """Insert a message for a session and return its auto-incremented row ID."""
        clean_id = _validate_non_empty(session_id, "session_id")
        if role not in VALID_ROLES:
            raise ValueError(f"Invalid role {role!r}; expected one of {sorted(VALID_ROLES)}.")
        if status not in VALID_MESSAGE_STATUSES:
            raise ValueError(
                f"Invalid status {status!r}; expected one of {sorted(VALID_MESSAGE_STATUSES)}."
            )
        if not isinstance(content, str):
            raise ValueError("content must be a string.")

        now = _utc_now()
        with closing(self._connect()) as conn:
            with conn:
                cursor = conn.execute(
                    """
                    INSERT INTO messages (
                        session_id, role, content, status, request_id, model_used, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (clean_id, role, content, status, request_id, model_used, now),
                )
                message_id = int(cursor.lastrowid)
        logger.info(
            "Saved message id=%d session=%s role=%s status=%s",
            message_id,
            clean_id,
            role,
            status,
        )
        return message_id

    def update_message_status(self, message_id: int, status: str) -> None:
        """Update the status of an existing message."""
        if not isinstance(message_id, int) or message_id <= 0:
            raise ValueError("message_id must be a positive integer.")
        if status not in VALID_MESSAGE_STATUSES:
            raise ValueError(
                f"Invalid status {status!r}; expected one of {sorted(VALID_MESSAGE_STATUSES)}."
            )

        with closing(self._connect()) as conn:
            with conn:
                cursor = conn.execute(
                    "UPDATE messages SET status = ? WHERE id = ?",
                    (status, message_id),
                )
                if cursor.rowcount == 0:
                    raise ValueError(f"Message with id={message_id} was not found.")
        logger.info("Updated message id=%d status=%s", message_id, status)

    def update_message_content(self, message_id: int, content: str) -> None:
        """Update the text content of an existing message."""
        if not isinstance(message_id, int) or message_id <= 0:
            raise ValueError("message_id must be a positive integer.")
        if not isinstance(content, str):
            raise ValueError("content must be a string.")

        with closing(self._connect()) as conn:
            with conn:
                cursor = conn.execute(
                    "UPDATE messages SET content = ? WHERE id = ?",
                    (content, message_id),
                )
                if cursor.rowcount == 0:
                    raise ValueError(f"Message with id={message_id} was not found.")
        logger.debug("Updated content for message id=%d (len=%d)", message_id, len(content))

    def update_message_model(self, message_id: int, model_used: str) -> None:
        """Update the `model_used` column of an existing message."""
        if not isinstance(message_id, int) or message_id <= 0:
            raise ValueError("message_id must be a positive integer.")
        clean_model = _validate_non_empty(model_used, "model_used")
        with closing(self._connect()) as conn:
            with conn:
                cursor = conn.execute(
                    "UPDATE messages SET model_used = ? WHERE id = ?",
                    (clean_model, message_id),
                )
                if cursor.rowcount == 0:
                    raise ValueError(f"Message with id={message_id} was not found.")

    def get_latest_session_id(self) -> str | None:
        """Return the most recently created session ID, or None if no sessions exist."""
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT id FROM sessions ORDER BY created_at DESC, rowid DESC LIMIT 1"
            ).fetchone()
        return str(row["id"]) if row is not None else None

    def get_messages(
        self,
        session_id: str,
        limit: int = 20,
        include_discarded: bool = False,
        statuses: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Return up to `limit` most recent messages for a session, ordered oldest-first."""
        clean_id = _validate_non_empty(session_id, "session_id")
        if not isinstance(limit, int) or limit <= 0:
            raise ValueError("limit must be a positive integer.")

        if statuses is not None:
            if not isinstance(statuses, list):
                raise ValueError("statuses must be a list of valid message statuses.")
            if not statuses:
                return []
            for status in statuses:
                if status not in VALID_MESSAGE_STATUSES:
                    raise ValueError(
                        f"Invalid status {status!r}; expected one of {sorted(VALID_MESSAGE_STATUSES)}."
                    )
            placeholders = ", ".join("?" for _ in statuses)
            query = (
                "SELECT id, session_id, role, content, status, request_id, model_used, created_at "
                f"FROM messages WHERE session_id = ? AND status IN ({placeholders}) "
                "ORDER BY id DESC LIMIT ?"
            )
            params: tuple[Any, ...] = (clean_id, *statuses, limit)
            with closing(self._connect()) as conn:
                rows = conn.execute(query, params).fetchall()
        else:
            with closing(self._connect()) as conn:
                if include_discarded:
                    rows = conn.execute(
                        """
                        SELECT id, session_id, role, content, status, request_id, model_used, created_at
                        FROM messages
                        WHERE session_id = ?
                        ORDER BY id DESC
                        LIMIT ?
                        """,
                        (clean_id, limit),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        """
                        SELECT id, session_id, role, content, status, request_id, model_used, created_at
                        FROM messages
                        WHERE session_id = ? AND status != 'discarded'
                        ORDER BY id DESC
                        LIMIT ?
                        """,
                        (clean_id, limit),
                    ).fetchall()

        results = [dict(row) for row in reversed(rows)]
        logger.debug("Fetched %d messages for session=%s", len(results), clean_id)
        return results

    def log_request(
        self,
        request_id: str,
        session_id: str,
        seq: int,
        route: str,
        model: str,
        latency_ms: float,
        outcome: str,
        error: str | None = None,
        first_token_ms: float | None = None,
    ) -> int:
        """Record an LLM routing/execution attempt in `request_log` and return its ID."""
        clean_req = _validate_non_empty(request_id, "request_id")
        clean_sess = _validate_non_empty(session_id, "session_id")
        clean_route = _validate_non_empty(route, "route")
        clean_model = _validate_non_empty(model, "model")
        clean_outcome = _validate_non_empty(outcome, "outcome")

        now = _utc_now()
        first_tok_val = float(first_token_ms) if first_token_ms is not None else None
        with closing(self._connect()) as conn:
            with conn:
                cursor = conn.execute(
                    """
                    INSERT INTO request_log (
                        request_id, session_id, seq, route, model, latency_ms, first_token_ms,
                        outcome, error, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        clean_req,
                        clean_sess,
                        seq,
                        clean_route,
                        clean_model,
                        float(latency_ms),
                        first_tok_val,
                        clean_outcome,
                        error,
                        now,
                    ),
                )
                row_id = int(cursor.lastrowid)
        logger.info(
            "Logged request_id=%s session=%s route=%s model=%s outcome=%s latency_ms=%.1f",
            clean_req,
            clean_sess,
            clean_route,
            clean_model,
            clean_outcome,
            float(latency_ms),
        )
        return row_id
