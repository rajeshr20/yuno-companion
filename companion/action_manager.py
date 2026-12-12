"""Versioned, idempotent, compare-and-set action lifecycle manager backed by SQLite."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import closing, contextmanager
from datetime import datetime, timedelta, timezone
import json
import logging
import sqlite3
from typing import Any

from companion.database import Database

logger = logging.getLogger(__name__)


def _utc_now() -> datetime:
    """Return the current UTC datetime."""
    return datetime.now(timezone.utc)


def _validate_non_empty(value: str, field_name: str) -> str:
    """Ensure string inputs are non-empty."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string.")
    return value.strip()


class ActionManager:
    """Synchronous manager for versioned reminder actions with atomic CAS execution."""

    def __init__(self, db: Database, execution_delay_s: float = 5.0) -> None:
        """Initialize the ActionManager with a Database and execution delay in seconds."""
        if execution_delay_s < 0:
            raise ValueError("execution_delay_s must be non-negative.")
        self.db = db
        self.execution_delay_s = execution_delay_s

    @contextmanager
    def _write_tx(self) -> Iterator[sqlite3.Connection]:
        """Open a SQLite connection in a `BEGIN IMMEDIATE` write transaction."""
        conn = self.db._connect()
        conn.isolation_level = None
        try:
            conn.execute("BEGIN IMMEDIATE")
            yield conn
            conn.execute("COMMIT")
        except BaseException:
            try:
                conn.execute("ROLLBACK")
            except sqlite3.Error:
                pass
            raise
        finally:
            conn.close()

    @staticmethod
    def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
        """Convert a SQLite action row to a dict with parsed `payload`."""
        data = dict(row)
        data["payload"] = json.loads(data["payload_json"])
        return data

    def create_reminder(
        self,
        session_id: str,
        task: str,
        time: str,
        request_id: str,
    ) -> dict[str, Any]:
        """Create a version-1 PENDING reminder idempotently for `(session_id, request_id)`."""
        clean_sess = _validate_non_empty(session_id, "session_id")
        clean_task = _validate_non_empty(task, "task")
        clean_time = _validate_non_empty(time, "time")
        clean_req = _validate_non_empty(request_id, "request_id")

        idempotency_key = f"{clean_sess}:{clean_req}:create_reminder"
        now_dt = _utc_now()
        now_iso = now_dt.isoformat()
        execute_after_iso = (now_dt + timedelta(seconds=self.execution_delay_s)).isoformat()
        payload_json = json.dumps({"task": clean_task, "time": clean_time})

        with self._write_tx() as conn:
            existing = conn.execute(
                "SELECT * FROM actions WHERE idempotency_key = ?",
                (idempotency_key,),
            ).fetchone()
            if existing is not None:
                return {"ok": True, **self._row_to_dict(existing)}

            conn.execute(
                "INSERT OR IGNORE INTO sessions (id, created_at) VALUES (?, ?)",
                (clean_sess, now_iso),
            )
            cursor = conn.execute(
                """
                INSERT INTO actions (
                    session_id, action_type, payload_json, idempotency_key, version,
                    status, supersedes_id, request_id, created_at, updated_at,
                    executed_at, execute_after, root_id
                ) VALUES (?, 'reminder', ?, ?, 1, 'PENDING', NULL, ?, ?, ?, NULL, ?, NULL)
                """,
                (
                    clean_sess,
                    payload_json,
                    idempotency_key,
                    clean_req,
                    now_iso,
                    now_iso,
                    execute_after_iso,
                ),
            )
            new_id = int(cursor.lastrowid)
            conn.execute("UPDATE actions SET root_id = ? WHERE id = ?", (new_id, new_id))
            created = conn.execute("SELECT * FROM actions WHERE id = ?", (new_id,)).fetchone()

        logger.info("Created reminder id=%d session=%s time=%s", new_id, clean_sess, clean_time)
        return {"ok": True, **self._row_to_dict(created)}

    def modify_reminder(
        self,
        session_id: str,
        target_id: int,
        changes: dict[str, Any],
        request_id: str,
    ) -> dict[str, Any]:
        """Atomically supersede `target_id` and insert `version + 1` as PENDING."""
        clean_sess = _validate_non_empty(session_id, "session_id")
        clean_req = _validate_non_empty(request_id, "request_id")
        if not isinstance(target_id, int) or target_id <= 0:
            raise ValueError("target_id must be a positive integer.")
        if not isinstance(changes, dict) or not changes:
            raise ValueError("changes must be a non-empty dict.")

        idempotency_key = f"{clean_sess}:{clean_req}:modify:{target_id}"
        now_dt = _utc_now()
        now_iso = now_dt.isoformat()
        execute_after_iso = (now_dt + timedelta(seconds=self.execution_delay_s)).isoformat()

        with self._write_tx() as conn:
            existing = conn.execute(
                "SELECT * FROM actions WHERE idempotency_key = ?",
                (idempotency_key,),
            ).fetchone()
            if existing is not None:
                return {"ok": True, **self._row_to_dict(existing)}

            target = conn.execute(
                "SELECT * FROM actions WHERE id = ? AND session_id = ?",
                (target_id, clean_sess),
            ).fetchone()
            if target is None:
                return {"ok": False, "reason": "target not found"}
            if target["status"] not in ("PENDING", "EXECUTED"):
                return {"ok": False, "reason": f"target status is {target['status']}"}

            root_id = int(target["root_id"]) if target["root_id"] is not None else int(target["id"])
            latest = conn.execute(
                """
                SELECT id FROM actions
                WHERE COALESCE(root_id, id) = ?
                ORDER BY version DESC, id DESC
                LIMIT 1
                """,
                (root_id,),
            ).fetchone()
            if latest is None or int(latest["id"]) != target_id:
                return {"ok": False, "reason": "target is not the latest version"}

            cur = conn.execute(
                """
                UPDATE actions
                SET status = 'SUPERSEDED', updated_at = ?
                WHERE id = ? AND status IN ('PENDING', 'EXECUTED')
                """,
                (now_iso, target_id),
            )
            if cur.rowcount == 0:
                return {"ok": False, "reason": "changed concurrently"}

            old_payload = json.loads(target["payload_json"])
            new_payload = {**old_payload, **changes}
            new_version = int(target["version"]) + 1

            cursor = conn.execute(
                """
                INSERT INTO actions (
                    session_id, action_type, payload_json, idempotency_key, version,
                    status, supersedes_id, request_id, created_at, updated_at,
                    executed_at, execute_after, root_id
                ) VALUES (?, ?, ?, ?, ?, 'PENDING', ?, ?, ?, ?, NULL, ?, ?)
                """,
                (
                    clean_sess,
                    target["action_type"],
                    json.dumps(new_payload),
                    idempotency_key,
                    new_version,
                    target_id,
                    clean_req,
                    now_iso,
                    now_iso,
                    execute_after_iso,
                    root_id,
                ),
            )
            new_id = int(cursor.lastrowid)
            created = conn.execute("SELECT * FROM actions WHERE id = ?", (new_id,)).fetchone()

        logger.info(
            "Modified reminder target=%d -> new_id=%d version=%d root_id=%d",
            target_id,
            new_id,
            new_version,
            root_id,
        )
        return {"ok": True, **self._row_to_dict(created)}

    def cancel_reminder(
        self,
        session_id: str,
        target_id: int,
        request_id: str,
    ) -> dict[str, Any]:
        """Atomically transition a PENDING or EXECUTED reminder to CANCELLED."""
        clean_sess = _validate_non_empty(session_id, "session_id")
        clean_req = _validate_non_empty(request_id, "request_id")
        if not isinstance(target_id, int) or target_id <= 0:
            raise ValueError("target_id must be a positive integer.")

        now_iso = _utc_now().isoformat()
        with self._write_tx() as conn:
            target = conn.execute(
                "SELECT * FROM actions WHERE id = ? AND session_id = ?",
                (target_id, clean_sess),
            ).fetchone()
            if target is None:
                return {"ok": False, "reason": "target not found"}
            if target["status"] == "CANCELLED":
                return {"ok": True, **self._row_to_dict(target)}
            if target["status"] not in ("PENDING", "EXECUTED"):
                return {"ok": False, "reason": f"target status is {target['status']}"}

            cur = conn.execute(
                """
                UPDATE actions
                SET status = 'CANCELLED', updated_at = ?
                WHERE id = ? AND status IN ('PENDING', 'EXECUTED')
                """,
                (now_iso, target_id),
            )
            if cur.rowcount == 0:
                return {"ok": False, "reason": "changed concurrently"}

            updated = conn.execute("SELECT * FROM actions WHERE id = ?", (target_id,)).fetchone()

        logger.info("Cancelled reminder id=%d session=%s", target_id, clean_sess)
        return {"ok": True, **self._row_to_dict(updated)}

    def execute_action(self, action_id: int) -> bool:
        """Atomically execute a PENDING action via CAS; return True only if executed here."""
        if not isinstance(action_id, int) or action_id <= 0:
            raise ValueError("action_id must be a positive integer.")

        now_iso = _utc_now().isoformat()
        with self._write_tx() as conn:
            cur = conn.execute(
                """
                UPDATE actions
                SET status = 'EXECUTED', executed_at = ?, updated_at = ?
                WHERE id = ? AND status = 'PENDING'
                """,
                (now_iso, now_iso, action_id),
            )
            if cur.rowcount == 1:
                logger.info("Executed action id=%d", action_id)
                return True

            row = conn.execute("SELECT status FROM actions WHERE id = ?", (action_id,)).fetchone()
            reason = f"status={row['status']}" if row is not None else "not found"
            logger.info("Skipped execution for action id=%d (%s)", action_id, reason)
            return False

    def run_due_actions(self, now: datetime | str | None = None) -> list[int]:
        """Find PENDING actions with `execute_after <= now` and execute each atomically."""
        if now is None:
            now_iso = _utc_now().isoformat()
        elif isinstance(now, datetime):
            now_iso = now.astimezone(timezone.utc).isoformat()
        else:
            now_iso = str(now)

        with closing(self.db._connect()) as conn:
            rows = conn.execute(
                """
                SELECT id FROM actions
                WHERE status = 'PENDING' AND execute_after IS NOT NULL AND execute_after <= ?
                ORDER BY id ASC
                """,
                (now_iso,),
            ).fetchall()

        executed_ids: list[int] = []
        for row in rows:
            action_id = int(row["id"])
            if self.execute_action(action_id):
                executed_ids.append(action_id)
        return executed_ids

    def list_actions(self, session_id: str) -> list[dict[str, Any]]:
        """Return all action versions for `session_id`, newest first."""
        clean_sess = _validate_non_empty(session_id, "session_id")
        with closing(self.db._connect()) as conn:
            rows = conn.execute(
                "SELECT * FROM actions WHERE session_id = ? ORDER BY id DESC",
                (clean_sess,),
            ).fetchall()
        return [self._row_to_dict(row) for row in rows]

    def active_reminders(self, session_id: str) -> list[dict[str, Any]]:
        """Return the latest version of each reminder chain with status PENDING or EXECUTED."""
        clean_sess = _validate_non_empty(session_id, "session_id")
        with closing(self.db._connect()) as conn:
            rows = conn.execute(
                """
                SELECT a.*
                FROM actions a
                INNER JOIN (
                    SELECT COALESCE(root_id, id) AS chain_root, MAX(version) AS max_version
                    FROM actions
                    WHERE session_id = ? AND action_type = 'reminder'
                    GROUP BY COALESCE(root_id, id)
                ) latest
                ON COALESCE(a.root_id, a.id) = latest.chain_root AND a.version = latest.max_version
                WHERE a.session_id = ? AND a.status IN ('PENDING', 'EXECUTED')
                ORDER BY a.id ASC
                """,
                (clean_sess, clean_sess),
            ).fetchall()
        return [self._row_to_dict(row) for row in rows]
