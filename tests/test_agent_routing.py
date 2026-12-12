"""Integration tests for AgentManager + ModelRouter end-to-end routing and privacy."""

from __future__ import annotations

import asyncio
from contextlib import closing
import inspect
from pathlib import Path
import sqlite3

import pytest

from companion import llm_clients
from companion.action_manager import ActionManager
from companion.agent_manager import AgentManager
from companion.database import Database
from companion.intent import Intent, RuleIntentParser
from companion.llm_clients import FakeLLM, LLMTransientError, stream_with_retry
from companion.memory import FakeEmbedder, MemoryStore, RuleFactExtractor
from companion.model_router import SENSITIVE_BLOCKED_ERROR, ModelRouter, RouterState


class _RecordingIntentParser:
    def __init__(self) -> None:
        self.calls = 0

    async def parse(self, text: str, active_reminders: list) -> Intent:
        self.calls += 1
        return Intent(kind="chat", confidence=1.0)


class _RecordingFactExtractor:
    def __init__(self) -> None:
        self.calls = 0

    async def extract(self, text: str) -> list:
        self.calls += 1
        return []


def _fetch_logs(db_path: Path) -> list[dict]:
    with closing(sqlite3.connect(db_path)) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute("SELECT * FROM request_log ORDER BY id ASC").fetchall()
    return [dict(r) for r in rows]


def _make_routed_agent(
    db: Database,
    local: FakeLLM,
    cloud: FakeLLM,
    *,
    with_memory: bool = True,
    rec_intent: _RecordingIntentParser | None = None,
    rec_facts: _RecordingFactExtractor | None = None,
) -> AgentManager:
    router = ModelRouter(local=local, cloud=cloud, state=RouterState())
    mem_store = MemoryStore(db=db, embedder=FakeEmbedder()) if with_memory else None
    return AgentManager(
        db=db,
        llm=cloud,
        action_manager=ActionManager(db=db, execution_delay_s=0.5),
        rule_parser=RuleIntentParser(),
        llm_parser=rec_intent,  # type: ignore[arg-type]
        memory_store=mem_store,
        rule_fact_extractor=RuleFactExtractor(),
        llm_fact_extractor=rec_facts,  # type: ignore[arg-type]
        router=router,
    )


async def test_smalltalk_routes_local_and_skips_cloud(tmp_path: Path) -> None:
    db_file = tmp_path / "companion.db"
    db = Database(db_file)
    local = FakeLLM(chunks=["Hey!"], name="local-qwen")
    cloud = FakeLLM(chunks=["Cloud"], name="cloud-gemini")
    agent = _make_routed_agent(db, local, cloud)

    events = [e async for e in agent.handle_message("s1", "hi")]

    assert cloud.calls == 0
    assert local.calls == 1
    assert events[-1]["type"] == "done"
    assert events[-1]["model"] == "local-qwen"

    msgs = db.get_messages("s1")
    assert msgs[-1]["model_used"] == "local-qwen"
    logs = _fetch_logs(db_file)
    assert logs[-1]["route"] == "local"
    assert logs[-1]["model"] == "local-qwen"


async def test_complex_message_routes_cloud(tmp_path: Path) -> None:
    db_file = tmp_path / "companion.db"
    db = Database(db_file)
    local = FakeLLM(chunks=["Local"], name="local-qwen")
    cloud = FakeLLM(chunks=["Detailed answer."], name="cloud-gemini")
    agent = _make_routed_agent(db, local, cloud)

    events = [
        e
        async for e in agent.handle_message(
            "s1",
            "Explain the difference between TCP and UDP with examples",
        )
    ]

    assert cloud.calls == 1
    assert local.calls == 0
    assert events[-1]["type"] == "done"
    logs = _fetch_logs(db_file)
    assert logs[-1]["route"] == "cloud"
    assert logs[-1]["model"] == "cloud-gemini"


async def test_cloud_always_failing_falls_back_to_local(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    orig_retry = stream_with_retry
    max_retries = int(inspect.signature(orig_retry).parameters["max_retries"].default)
    monkeypatch.setattr(
        llm_clients,
        "stream_with_retry",
        lambda make_stream, **kw: orig_retry(
            make_stream,
            max_retries=kw.get("max_retries", max_retries),
            base_delay=0.001,
        ),
    )

    db_file = tmp_path / "companion.db"
    db = Database(db_file)
    local = FakeLLM(chunks=["Local fallback answer."], name="local-qwen")
    cloud = FakeLLM(chunks=["Cloud"], fail_times=100, fail_with=LLMTransientError, name="cloud-gemini")
    agent = _make_routed_agent(db, local, cloud)

    events = [e async for e in agent.handle_message("s1", "Explain gravity in detail")]
    final_route = [e for e in events if e["type"] == "route" and e.get("final")][-1]
    assert final_route["route"] == "local"
    assert final_route["fallback_from"] == "cloud"
    assert final_route["notice"]

    msgs = db.get_messages("s1")
    assert msgs[-1]["status"] == "complete"
    assert msgs[-1]["content"] == "Local fallback answer."
    assert msgs[-1]["model_used"] == "local-qwen"

    logs = _fetch_logs(db_file)
    assert logs[-1]["route"] == "local_fallback"


async def test_cloud_failing_after_first_chunk_stays_interrupted_no_fallback(
    tmp_path: Path,
) -> None:
    db_file = tmp_path / "companion.db"
    db = Database(db_file)
    local = FakeLLM(chunks=["Local"], name="local-qwen")
    cloud = FakeLLM(
        chunks=["Partial ", "rest"],
        fail_times=1,
        fail_after_chunks=1,
        fail_with=LLMTransientError,
        name="cloud-gemini",
    )
    agent = _make_routed_agent(db, local, cloud)

    events = [e async for e in agent.handle_message("s1", "Explain gravity in detail")]
    assert events[-1]["type"] == "error"
    assert local.calls == 0

    msgs = db.get_messages("s1")
    assert msgs[-1]["status"] == "interrupted"


async def test_sensitive_message_never_calls_cloud_or_llm_parsers(tmp_path: Path) -> None:
    db = Database(tmp_path / "companion.db")
    local = FakeLLM(chunks=["Handled locally."], name="local-qwen")
    cloud = FakeLLM(chunks=["Cloud"], name="cloud-gemini")
    rec_intent = _RecordingIntentParser()
    rec_facts = _RecordingFactExtractor()
    agent = _make_routed_agent(db, local, cloud, rec_intent=rec_intent, rec_facts=rec_facts)

    events = [
        e
        async for e in agent.handle_message(
            "s1",
            "my password is hunter2 and explain recursion in detail",
        )
    ]

    assert cloud.calls == 0
    assert rec_intent.calls == 0
    assert rec_facts.calls == 0
    assert any(e["type"] == "memory" and e["status"] == "rejected" for e in events)
    assert events[-1]["type"] == "done"


async def test_sensitive_with_local_unavailable_is_privacy_blocked(tmp_path: Path) -> None:
    db_file = tmp_path / "companion.db"
    db = Database(db_file)
    local = FakeLLM(chunks=["Unused"], name="local-qwen", available=False)
    cloud = FakeLLM(chunks=["Cloud"], name="cloud-gemini")
    agent = _make_routed_agent(db, local, cloud)

    events = [e async for e in agent.handle_message("s1", "my password is hunter2")]

    assert cloud.calls == 0
    assert events[-1]["type"] == "error"
    assert events[-1]["message"] == SENSITIVE_BLOCKED_ERROR

    msgs = db.get_messages("s1")
    assert msgs[0]["role"] == "user"
    assert msgs[0]["content"] == "my password is hunter2"
    assert msgs[1]["role"] == "assistant"
    assert msgs[1]["status"] == "interrupted"

    logs = _fetch_logs(db_file)
    assert logs[-1]["outcome"] == "privacy_blocked"


async def test_simulate_cloud_outage_routes_local_without_calling_cloud(tmp_path: Path) -> None:
    db = Database(tmp_path / "companion.db")
    local = FakeLLM(chunks=["Simulated local."], name="local-qwen")
    cloud = FakeLLM(chunks=["Cloud"], name="cloud-gemini")
    agent = _make_routed_agent(db, local, cloud)

    events = [
        e
        async for e in agent.handle_message(
            "s1",
            "Explain how transformers work",
            simulate_cloud_outage=True,
        )
    ]

    assert cloud.calls == 0
    assert local.calls == 1
    assert events[-1]["type"] == "done"


async def test_first_token_ms_recorded_and_positive(tmp_path: Path) -> None:
    db_file = tmp_path / "companion.db"
    db = Database(db_file)
    local = FakeLLM(chunks=["Hi"], delay_s=0.01, name="local-qwen")
    cloud = FakeLLM(chunks=["Cloud"], name="cloud-gemini")
    agent = _make_routed_agent(db, local, cloud)

    _ = [e async for e in agent.handle_message("s1", "hi")]

    logs = _fetch_logs(db_file)
    assert logs[-1]["first_token_ms"] is not None
    assert logs[-1]["first_token_ms"] > 0.0


async def test_agent_manager_without_router_uses_direct_route(tmp_path: Path) -> None:
    db_file = tmp_path / "companion.db"
    db = Database(db_file)
    llm = FakeLLM(chunks=["Direct reply."], name="direct-fake")
    agent = AgentManager(db=db, llm=llm)

    events = [e async for e in agent.handle_message("s1", "Hello")]
    assert events[-1]["type"] == "done"
    logs = _fetch_logs(db_file)
    assert logs[-1]["route"] == "direct"


async def test_two_concurrent_messages_with_router_discard_older(tmp_path: Path) -> None:
    db = Database(tmp_path / "companion.db")
    local = FakeLLM(chunks=["Local"], name="local-qwen")
    cloud = FakeLLM(chunks=["part1 ", "part2 ", "part3"], delay_s=0.05, name="cloud-gemini")
    agent = _make_routed_agent(db, local, cloud, with_memory=False)

    async def collect(text: str) -> list[dict]:
        return [e async for e in agent.handle_message("s1", text)]

    t_old = asyncio.create_task(collect("Explain question one"))
    await asyncio.sleep(0.02)
    t_new = asyncio.create_task(collect("Explain question two"))

    ev_old, ev_new = await asyncio.gather(t_old, t_new)
    assert ev_old[-1] == {"type": "stale"}
    assert ev_new[-1]["type"] == "done"

    all_msgs = db.get_messages("s1", include_discarded=True)
    user_by_content = {m["content"]: m for m in all_msgs if m["role"] == "user"}
    assistant_by_req = {m["request_id"]: m for m in all_msgs if m["role"] == "assistant"}
    assert (
        assistant_by_req[user_by_content["Explain question one"]["request_id"]]["status"]
        == "discarded"
    )
    assert (
        assistant_by_req[user_by_content["Explain question two"]["request_id"]]["status"]
        == "complete"
    )
