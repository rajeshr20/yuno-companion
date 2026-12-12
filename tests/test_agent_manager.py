"""Unit tests for companion.agent_manager using FakeLLM and a temporary SQLite DB."""

from __future__ import annotations

import asyncio
from contextlib import closing
from pathlib import Path
import sqlite3

import pytest

from companion.agent_manager import AgentManager
from companion.database import Database
from companion.llm_clients import FakeLLM, LLMTransientError


def _fetch_request_logs(db_path: Path) -> list[dict]:
    """Read all rows from request_log for test assertions."""
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    with closing(conn):
        rows = conn.execute("SELECT * FROM request_log ORDER BY id ASC").fetchall()
    return [dict(row) for row in rows]


async def test_full_answer_streams_tokens_and_saves_complete(tmp_path: Path) -> None:
    db_file = tmp_path / "companion.db"
    db = Database(db_file)
    llm = FakeLLM(chunks=["Hello", " ", "world!"])
    agent = AgentManager(db=db, llm=llm, system_prompt="Be helpful.")

    events = [event async for event in agent.handle_message("s1", "Hi")]

    tokens = [e["text"] for e in events if e["type"] == "token"]
    assert tokens == ["Hello", " ", "world!"]
    assert events[-1]["type"] == "done"
    assert events[-1]["model"] == "fake"

    msgs = db.get_messages("s1")
    assert len(msgs) == 2
    assert msgs[0]["role"] == "user"
    assert msgs[0]["content"] == "Hi"
    assert msgs[1]["role"] == "assistant"
    assert msgs[1]["content"] == "Hello world!"
    assert msgs[1]["status"] == "complete"


async def test_consumer_stops_mid_stream_leaves_interrupted_partial_text(tmp_path: Path) -> None:
    db = Database(tmp_path / "companion.db")
    llm = FakeLLM(chunks=["one ", "two ", "three ", "four"])
    agent = AgentManager(db=db, llm=llm, system_prompt="Be helpful.")

    gen = agent.handle_message("s1", "Count")
    received: list[str] = []
    async for event in gen:
        if event["type"] == "token":
            received.append(event["text"])
            if len(received) == 2:
                break
    await gen.aclose()

    assert received == ["one ", "two "]
    msgs = db.get_messages("s1")
    assert len(msgs) == 2
    assert msgs[1]["role"] == "assistant"
    assert msgs[1]["content"] == "one two "
    assert msgs[1]["status"] == "interrupted"


async def test_cancelling_task_mid_stream_raises_cancelled_error_and_saves_partial(
    tmp_path: Path,
) -> None:
    db = Database(tmp_path / "companion.db")
    llm = FakeLLM(chunks=["part1 ", "part2 ", "part3 ", "part4"], delay_s=0.1)
    agent = AgentManager(db=db, llm=llm, system_prompt="Be helpful.")

    async def consume() -> None:
        async for _ in agent.handle_message("s1", "Stream slowly"):
            pass

    task = asyncio.create_task(consume())
    await asyncio.sleep(0.25)
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task

    msgs = db.get_messages("s1")
    assert len(msgs) == 2
    assert msgs[1]["role"] == "assistant"
    assert msgs[1]["status"] == "interrupted"
    assert msgs[1]["content"].startswith("part1 ")


async def test_context_excludes_interrupted_assistant_messages(tmp_path: Path) -> None:
    db = Database(tmp_path / "companion.db")
    db.create_session("s1")
    db.add_message("s1", "user", "First question", status="complete")
    db.add_message("s1", "assistant", "Partial interrupted reply", status="interrupted")
    db.add_message("s1", "assistant", "Completed reply", status="complete")

    llm = FakeLLM(chunks=["Final answer"])
    agent = AgentManager(db=db, llm=llm, system_prompt="Be helpful.")

    _ = [event async for event in agent.handle_message("s1", "Follow-up")]

    assert llm.last_messages is not None
    contents = [m["content"] for m in llm.last_messages]
    assert "Partial interrupted reply" not in contents
    assert contents == ["First question", "Completed reply", "Follow-up"]


async def test_transient_error_exhausting_retries_yields_error_and_keeps_interrupted(
    tmp_path: Path,
) -> None:
    db_file = tmp_path / "companion.db"
    db = Database(db_file)
    llm = FakeLLM(chunks=["never"], fail_times=5, fail_with=LLMTransientError)
    agent = AgentManager(db=db, llm=llm, system_prompt="Be helpful.")

    events = [event async for event in agent.handle_message("s1", "Hello")]

    assert len(events) == 1
    assert events[0]["type"] == "error"

    msgs = db.get_messages("s1")
    assert len(msgs) == 2
    assert msgs[1]["role"] == "assistant"
    assert msgs[1]["status"] == "interrupted"

    logs = _fetch_request_logs(db_file)
    assert len(logs) == 1
    assert logs[0]["outcome"] == "error"


async def test_empty_input_yields_error_and_saves_nothing(tmp_path: Path) -> None:
    db_file = tmp_path / "companion.db"
    db = Database(db_file)
    llm = FakeLLM(chunks=["hi"])
    agent = AgentManager(db=db, llm=llm, system_prompt="Be helpful.")

    events = [event async for event in agent.handle_message("s1", "   ")]

    assert len(events) == 1
    assert events[0]["type"] == "error"
    assert db.session_exists("s1") is False
    assert db.get_messages("s1", include_discarded=True) == []
    assert _fetch_request_logs(db_file) == []


async def test_request_log_written_with_correct_outcome(tmp_path: Path) -> None:
    db_file = tmp_path / "companion.db"
    db = Database(db_file)
    llm = FakeLLM(chunks=["Done"])
    agent = AgentManager(db=db, llm=llm, system_prompt="Be helpful.")

    _ = [event async for event in agent.handle_message("s1", "Ping")]

    logs = _fetch_request_logs(db_file)
    assert len(logs) == 1
    assert logs[0]["session_id"] == "s1"
    assert logs[0]["model"] == "fake"
    assert logs[0]["outcome"] == "complete"
    assert logs[0]["error"] is None
