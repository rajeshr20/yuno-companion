"""Unit tests for companion.database."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from companion.database import Database


def test_schema_creates_all_five_tables(tmp_path: Path) -> None:
    db_file = tmp_path / "nested" / "companion.db"
    Database(db_file)

    conn = sqlite3.connect(db_file)
    try:
        rows = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
        ).fetchall()
        table_names = {row[0] for row in rows}
    finally:
        conn.close()

    assert {"sessions", "messages", "actions", "memories", "request_log"} <= table_names


def test_messages_saved_and_returned_oldest_first_with_limit(tmp_path: Path) -> None:
    db = Database(tmp_path / "companion.db")
    db.create_session("s1")

    db.add_message("s1", "user", "first")
    db.add_message("s1", "assistant", "second", model_used="fake-model")
    db.add_message("s1", "user", "third")
    db.add_message("s1", "assistant", "fourth")

    all_msgs = db.get_messages("s1")
    assert [m["content"] for m in all_msgs] == ["first", "second", "third", "fourth"]

    limited = db.get_messages("s1", limit=2)
    assert [m["content"] for m in limited] == ["third", "fourth"]


def test_update_message_status_discarded_hides_unless_included(tmp_path: Path) -> None:
    db = Database(tmp_path / "companion.db")
    db.create_session("s1")

    m1 = db.add_message("s1", "user", "keep me")
    m2 = db.add_message("s1", "assistant", "discard me")
    db.update_message_status(m2, "discarded")

    visible = db.get_messages("s1")
    assert [m["id"] for m in visible] == [m1]

    with_discarded = db.get_messages("s1", include_discarded=True)
    assert [m["id"] for m in with_discarded] == [m1, m2]
    assert with_discarded[1]["status"] == "discarded"


def test_invalid_role_raises_value_error(tmp_path: Path) -> None:
    db = Database(tmp_path / "companion.db")
    db.create_session("s1")

    with pytest.raises(ValueError):
        db.add_message("s1", "moderator", "hello")


def test_data_persists_across_database_instances(tmp_path: Path) -> None:
    db_file = tmp_path / "companion.db"
    db1 = Database(db_file)
    db1.create_session("s-persist")
    db1.add_message("s-persist", "user", "remember this")
    db1.log_request(
        request_id="req-1",
        session_id="s-persist",
        seq=1,
        route="local",
        model="qwen2.5:0.5b",
        latency_ms=42.5,
        outcome="success",
    )

    db2 = Database(db_file)
    assert db2.session_exists("s-persist") is True
    msgs = db2.get_messages("s-persist")
    assert len(msgs) == 1
    assert msgs[0]["content"] == "remember this"
