"""Integration tests for AgentManager + ActionManager + RuleIntentParser + concurrency."""

from __future__ import annotations

import asyncio
from contextlib import closing
from pathlib import Path
import sqlite3

from companion.action_manager import ActionManager
from companion.agent_manager import AgentManager
from companion.database import Database
from companion.intent import RuleIntentParser
from companion.llm_clients import FakeLLM


def _fetch_request_logs(db_path: Path) -> list[dict]:
    """Read all rows from request_log ordered by insertion."""
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    with closing(conn):
        rows = conn.execute("SELECT * FROM request_log ORDER BY id ASC").fetchall()
    return [dict(row) for row in rows]


def _make_agent(
    db: Database,
    llm: FakeLLM,
    execution_delay_s: float = 0.2,
) -> tuple[AgentManager, ActionManager]:
    """Build an AgentManager and ActionManager configured for deterministic tests."""
    am = ActionManager(db=db, execution_delay_s=execution_delay_s)
    rules = RuleIntentParser()
    agent = AgentManager(
        db=db,
        llm=llm,
        system_prompt="You are YUNO.",
        action_manager=am,
        rule_parser=rules,
    )
    return agent, am


async def test_create_reminder_via_handle_message_skips_llm(tmp_path: Path) -> None:
    db = Database(tmp_path / "companion.db")
    llm = FakeLLM(chunks=["should not be called"])
    agent, am = _make_agent(db, llm, execution_delay_s=0.5)

    events = [event async for event in agent.handle_message("s1", "Remind me to call Rahul at 6 PM")]

    assert llm.calls == 0
    assert any(e["type"] == "action" and e["action"]["ok"] is True for e in events)
    assert events[-1]["type"] == "done"

    actions = am.list_actions("s1")
    assert len(actions) == 1
    assert actions[0]["status"] == "PENDING"
    assert actions[0]["payload"] == {"task": "call Rahul", "time": "18:00"}

    msgs = db.get_messages("s1")
    assistant_msgs = [m for m in msgs if m["role"] == "assistant"]
    assert len(assistant_msgs) == 1
    assert assistant_msgs[0]["status"] == "complete"
    assert "6:00 PM" in assistant_msgs[0]["content"]


async def test_create_then_modify_reminder_executes_only_updated_time(tmp_path: Path) -> None:
    db = Database(tmp_path / "companion.db")
    llm = FakeLLM(chunks=["unused"])
    agent, am = _make_agent(db, llm, execution_delay_s=0.15)

    _ = [e async for e in agent.handle_message("s1", "remind me to call Rahul at 6 PM")]
    _ = [e async for e in agent.handle_message("s1", "Actually, make that 7 PM")]

    await asyncio.sleep(0.25)
    executed = am.run_due_actions()
    assert len(executed) == 1

    actions = am.list_actions("s1")
    executed_rows = [a for a in actions if a["status"] == "EXECUTED"]
    superseded_rows = [a for a in actions if a["status"] == "SUPERSEDED"]
    assert len(executed_rows) == 1
    assert executed_rows[0]["payload"]["time"] == "19:00"
    assert len(superseded_rows) == 1
    assert llm.calls == 0


async def test_two_concurrent_handle_message_calls_discard_older(tmp_path: Path) -> None:
    db = Database(tmp_path / "companion.db")
    llm = FakeLLM(chunks=["one ", "two ", "three"], delay_s=0.06)
    agent, _ = _make_agent(db, llm, execution_delay_s=0.2)

    async def collect(text: str) -> list[dict]:
        return [e async for e in agent.handle_message("s1", text)]

    task_older = asyncio.create_task(collect("First question"))
    await asyncio.sleep(0.03)
    task_newer = asyncio.create_task(collect("Second question"))

    events_older, events_newer = await asyncio.gather(task_older, task_newer)

    assert events_older[-1] == {"type": "stale"}
    assert events_newer[-1]["type"] == "done"

    all_msgs = db.get_messages("s1", include_discarded=True)
    user_by_content = {m["content"]: m for m in all_msgs if m["role"] == "user"}
    assistant_by_req = {m["request_id"]: m for m in all_msgs if m["role"] == "assistant"}
    assert len(assistant_by_req) == 2
    first_req_id = user_by_content["First question"]["request_id"]
    second_req_id = user_by_content["Second question"]["request_id"]
    assert assistant_by_req[first_req_id]["status"] == "discarded"
    assert assistant_by_req[second_req_id]["status"] == "complete"


async def test_submit_twice_quickly_cancels_first_and_completes_second(tmp_path: Path) -> None:
    db = Database(tmp_path / "companion.db")
    llm = FakeLLM(chunks=["part1 ", "part2 ", "part3 ", "part4"], delay_s=0.05)
    agent, _ = _make_agent(db, llm, execution_delay_s=0.2)

    first_task = asyncio.create_task(agent.submit("s1", "Tell me something long"))
    await asyncio.sleep(0.08)
    second_events = await agent.submit("s1", "Never mind, say hi")
    first_events = await first_task

    assert first_events == [{"type": "cancelled"}]
    assert second_events[-1]["type"] == "done"

    msgs = db.get_messages("s1", include_discarded=True)
    user_by_content = {m["content"]: m for m in msgs if m["role"] == "user"}
    assistant_by_req = {m["request_id"]: m for m in msgs if m["role"] == "assistant"}
    assert len(assistant_by_req) == 2
    first_req_id = user_by_content["Tell me something long"]["request_id"]
    second_req_id = user_by_content["Never mind, say hi"]["request_id"]
    assert assistant_by_req[first_req_id]["status"] == "interrupted"
    assert assistant_by_req[second_req_id]["status"] == "complete"


async def test_unrelated_chat_during_pending_window_does_not_cancel_reminder(tmp_path: Path) -> None:
    db = Database(tmp_path / "companion.db")
    llm = FakeLLM(chunks=["The sky is blue."])
    agent, am = _make_agent(db, llm, execution_delay_s=0.15)

    _ = [e async for e in agent.handle_message("s1", "Remind me to call Rahul at 6 PM")]
    _ = [e async for e in agent.handle_message("s1", "Why is the sky blue?")]

    await asyncio.sleep(0.25)
    executed = am.run_due_actions()
    assert len(executed) == 1

    actions = am.list_actions("s1")
    assert len(actions) == 1
    assert actions[0]["status"] == "EXECUTED"
    assert llm.calls == 1


async def test_request_log_rows_have_increasing_seq_numbers(tmp_path: Path) -> None:
    db_file = tmp_path / "companion.db"
    db = Database(db_file)
    llm = FakeLLM(chunks=["Hello!"])
    agent, _ = _make_agent(db, llm, execution_delay_s=0.5)

    _ = [e async for e in agent.handle_message("s1", "Remind me to call Rahul at 6 PM")]
    _ = [e async for e in agent.handle_message("s1", "Actually, make that 7 PM")]
    _ = [e async for e in agent.handle_message("s1", "How are you?")]

    logs = _fetch_request_logs(db_file)
    assert len(logs) == 3
    seqs = [row["seq"] for row in logs]
    assert seqs == [1, 2, 3]
    assert [row["outcome"] for row in logs] == ["action_ok", "action_ok", "complete"]


async def test_rule_parser_end_to_end_actually_make_that_7_pm_no_llm_parser(tmp_path: Path) -> None:
    db = Database(tmp_path / "companion.db")
    llm = FakeLLM(chunks=["unused"])
    am = ActionManager(db=db, execution_delay_s=0.15)
    agent = AgentManager(
        db=db,
        llm=llm,
        system_prompt="You are YUNO.",
        action_manager=am,
        rule_parser=RuleIntentParser(),
        llm_parser=None,
    )

    _ = [e async for e in agent.handle_message("s1", "Remind me to call Rahul at 6 PM")]
    events = [e async for e in agent.handle_message("s1", "Actually, make that 7 PM")]

    assert any(e["type"] == "action" and e["action"]["ok"] is True for e in events)
    await asyncio.sleep(0.25)
    executed = am.run_due_actions()
    assert len(executed) == 1

    executed_rows = [a for a in am.list_actions("s1") if a["status"] == "EXECUTED"]
    assert len(executed_rows) == 1
    assert executed_rows[0]["payload"]["time"] == "19:00"
    assert llm.calls == 0
