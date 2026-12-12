"""Unit and concurrency tests for companion.action_manager and database.next_seq."""

from __future__ import annotations

import asyncio
from pathlib import Path
import time

from companion.action_manager import ActionManager
from companion.database import Database


def test_six_pm_to_seven_pm_scenario(tmp_path: Path) -> None:
    db = Database(tmp_path / "companion.db")
    am = ActionManager(db, execution_delay_s=0.15)

    v1 = am.create_reminder("s1", "call Rahul", "18:00", "req-1")
    assert v1["ok"] is True
    assert v1["version"] == 1
    assert v1["status"] == "PENDING"
    assert v1["root_id"] == v1["id"]

    v2 = am.modify_reminder("s1", v1["id"], {"time": "19:00"}, "req-2")
    assert v2["ok"] is True
    assert v2["version"] == 2
    assert v2["supersedes_id"] == v1["id"]
    assert v2["root_id"] == v1["root_id"]

    time.sleep(0.25)
    executed = am.run_due_actions()
    assert executed == [v2["id"]]

    actions = am.list_actions("s1")
    by_id = {a["id"]: a for a in actions}
    assert by_id[v1["id"]]["status"] == "SUPERSEDED"
    assert by_id[v2["id"]]["status"] == "EXECUTED"
    assert by_id[v2["id"]]["payload"]["time"] == "19:00"


def test_modify_after_execution_reschedules(tmp_path: Path) -> None:
    db = Database(tmp_path / "companion.db")
    am = ActionManager(db, execution_delay_s=0.05)

    v1 = am.create_reminder("s1", "take meds", "18:00", "req-1")
    time.sleep(0.1)
    assert am.run_due_actions() == [v1["id"]]

    v2 = am.modify_reminder("s1", v1["id"], {"time": "20:00"}, "req-2")
    assert v2["ok"] is True
    assert v2["status"] == "PENDING"

    time.sleep(0.1)
    assert am.run_due_actions() == [v2["id"]]

    by_id = {a["id"]: a for a in am.list_actions("s1")}
    assert by_id[v1["id"]]["status"] == "SUPERSEDED"
    assert by_id[v2["id"]]["status"] == "EXECUTED"
    assert by_id[v2["id"]]["payload"]["time"] == "20:00"


def test_execute_action_twice_returns_true_then_false(tmp_path: Path) -> None:
    db = Database(tmp_path / "companion.db")
    am = ActionManager(db, execution_delay_s=0.0)

    v1 = am.create_reminder("s1", "drink water", "15:00", "req-1")
    assert am.execute_action(v1["id"]) is True
    assert am.execute_action(v1["id"]) is False


async def test_ten_concurrent_run_due_actions_execute_each_once(tmp_path: Path) -> None:
    db = Database(tmp_path / "companion.db")
    am = ActionManager(db, execution_delay_s=0.05)

    r1 = am.create_reminder("s1", "task 1", "18:00", "req-1")
    r2 = am.create_reminder("s1", "task 2", "19:00", "req-2")
    await asyncio.sleep(0.1)

    results = await asyncio.gather(*(asyncio.to_thread(am.run_due_actions) for _ in range(10)))
    all_executed = [action_id for batch in results for action_id in batch]
    assert sorted(all_executed) == sorted([r1["id"], r2["id"]])


async def test_two_concurrent_modifications_only_one_succeeds(tmp_path: Path) -> None:
    db = Database(tmp_path / "companion.db")
    am = ActionManager(db, execution_delay_s=1.0)

    v1 = am.create_reminder("s1", "call Rahul", "18:00", "req-1")

    res_a, res_b = await asyncio.gather(
        asyncio.to_thread(am.modify_reminder, "s1", v1["id"], {"time": "19:00"}, "req-a"),
        asyncio.to_thread(am.modify_reminder, "s1", v1["id"], {"time": "20:00"}, "req-b"),
    )

    outcomes = [res_a["ok"], res_b["ok"]]
    assert outcomes.count(True) == 1
    assert outcomes.count(False) == 1

    active = am.active_reminders("s1")
    assert len(active) == 1
    assert active[0]["payload"]["time"] in ("19:00", "20:00")


def test_create_reminder_idempotency_same_request_id(tmp_path: Path) -> None:
    db = Database(tmp_path / "companion.db")
    am = ActionManager(db, execution_delay_s=0.5)

    first = am.create_reminder("s1", "call Rahul", "18:00", "req-dup")
    second = am.create_reminder("s1", "call Rahul", "18:00", "req-dup")

    assert first["id"] == second["id"]
    assert len(am.list_actions("s1")) == 1


def test_cancel_before_due_never_executes(tmp_path: Path) -> None:
    db = Database(tmp_path / "companion.db")
    am = ActionManager(db, execution_delay_s=0.1)

    v1 = am.create_reminder("s1", "call Rahul", "18:00", "req-1")
    cancel_res = am.cancel_reminder("s1", v1["id"], "req-cancel")
    assert cancel_res["ok"] is True
    assert cancel_res["status"] == "CANCELLED"

    time.sleep(0.2)
    assert am.run_due_actions() == []
    assert am.active_reminders("s1") == []


def test_cancel_twice_is_idempotent_regardless_of_request_id(tmp_path: Path) -> None:
    db = Database(tmp_path / "companion.db")
    am = ActionManager(db, execution_delay_s=0.5)

    v1 = am.create_reminder("s1", "call Rahul", "18:00", "req-1")
    first = am.cancel_reminder("s1", v1["id"], "req-cancel-1")
    second = am.cancel_reminder("s1", v1["id"], "req-cancel-2")

    assert first["ok"] is True
    assert first["status"] == "CANCELLED"
    assert second["ok"] is True
    assert second["status"] == "CANCELLED"
    assert second["id"] == first["id"]


def test_restart_safety_new_action_manager_executes_due_action(tmp_path: Path) -> None:
    db_file = tmp_path / "companion.db"
    db1 = Database(db_file)
    am1 = ActionManager(db1, execution_delay_s=0.15)
    v1 = am1.create_reminder("s1", "check backup", "21:00", "req-1")

    time.sleep(0.25)

    db2 = Database(db_file)
    am2 = ActionManager(db2, execution_delay_s=0.15)
    assert am2.run_due_actions() == [v1["id"]]


async def test_next_seq_twenty_concurrent_calls_unique_consecutive(tmp_path: Path) -> None:
    db = Database(tmp_path / "companion.db")
    db.create_session("s-seq")

    seqs = await asyncio.gather(*(asyncio.to_thread(db.next_seq, "s-seq") for _ in range(20)))
    assert sorted(seqs) == list(range(1, 21))
    assert db.is_latest_seq("s-seq", 20) is True
    assert db.is_latest_seq("s-seq", 19) is False
