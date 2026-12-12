"""Integration tests for AgentManager + MemoryStore + BASE_SYSTEM_PROMPT."""

from __future__ import annotations

from contextlib import closing
from pathlib import Path
import sqlite3

from companion.action_manager import ActionManager
from companion.agent_manager import BASE_SYSTEM_PROMPT, AgentManager
from companion.database import Database
from companion.intent import RuleIntentParser
from companion.llm_clients import FakeLLM
from companion.memory import FakeEmbedder, MemoryStore, RuleFactExtractor


class _RecordingFakeLLM(FakeLLM):
    """FakeLLM that captures every `system` prompt passed to `stream()`."""

    def __init__(self, chunks: list[str]) -> None:
        super().__init__(chunks=chunks)
        self.system_prompts: list[str | None] = []

    async def stream(self, messages: list[dict[str, str]], system: str | None = None):
        self.system_prompts.append(system)
        async for chunk in super().stream(messages, system=system):
            yield chunk


class _BrokenMemoryStore(MemoryStore):
    """MemoryStore subclass that raises on upsert/retrieve to test graceful fallback."""

    async def upsert(self, fact, session_id: str, request_id: str) -> dict:
        raise RuntimeError("Simulated store write failure.")

    async def retrieve(self, query: str, k: int = 3, min_score: float = 0.0, margin: float = 0.10) -> list:
        raise RuntimeError("Simulated store read failure.")


def _make_agent(
    db: Database,
    llm: _RecordingFakeLLM,
    embedder: FakeEmbedder | None = None,
    store: MemoryStore | None = None,
) -> tuple[AgentManager, MemoryStore]:
    am = ActionManager(db=db, execution_delay_s=0.5)
    mem_store = store if store is not None else MemoryStore(db=db, embedder=embedder or FakeEmbedder())
    agent = AgentManager(
        db=db,
        llm=llm,
        action_manager=am,
        rule_parser=RuleIntentParser(),
        memory_store=mem_store,
        rule_fact_extractor=RuleFactExtractor(),
        memory_top_k=3,
        memory_min_score=0.0,
        memory_margin=0.10,
    )
    return agent, mem_store


def _count_memories(db_path: Path) -> int:
    with closing(sqlite3.connect(db_path)) as conn:
        return int(conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0])


async def test_fact_persists_across_sessions_in_system_prompt(tmp_path: Path) -> None:
    db = Database(tmp_path / "companion.db")
    llm = _RecordingFakeLLM(chunks=["Got it."])
    agent, _ = _make_agent(db, llm)

    events1 = [e async for e in agent.handle_message("s1", "I live in Chennai")]
    mem_events = [e for e in events1 if e["type"] == "memory"]
    assert mem_events == [
        {
            "type": "memory",
            "status": "created",
            "key": "city",
            "old_value": None,
            "new_value": "Chennai",
        }
    ]

    _ = [e async for e in agent.handle_message("s2", "Where do I live?")]
    assert llm.system_prompts[-1] is not None
    assert "The user lives in Chennai" in llm.system_prompts[-1]


async def test_correction_replaces_old_fact_in_later_session_prompt(tmp_path: Path) -> None:
    db = Database(tmp_path / "companion.db")
    llm = _RecordingFakeLLM(chunks=["Okay."])
    agent, _ = _make_agent(db, llm)

    _ = [e async for e in agent.handle_message("s1", "I live in Chennai")]
    events2 = [e async for e in agent.handle_message("s2", "Actually I moved to Bangalore")]
    mem_events = [e for e in events2 if e["type"] == "memory"]
    assert mem_events == [
        {
            "type": "memory",
            "status": "updated",
            "key": "city",
            "old_value": "Chennai",
            "new_value": "Bangalore",
        }
    ]

    _ = [e async for e in agent.handle_message("s3", "Where do I live?")]
    prompt = llm.system_prompts[-1] or ""
    assert "The user lives in Bangalore" in prompt
    assert "Chennai" not in prompt


async def test_temporary_statement_writes_nothing_and_never_appears(tmp_path: Path) -> None:
    db_file = tmp_path / "companion.db"
    db = Database(db_file)
    llm = _RecordingFakeLLM(chunks=["Take care."])
    agent, _ = _make_agent(db, llm)

    events = [e async for e in agent.handle_message("s1", "I am tired today")]
    mem_events = [e for e in events if e["type"] == "memory"]
    assert len(mem_events) == 1
    assert mem_events[0]["status"] == "temporary"
    assert _count_memories(db_file) == 0

    _ = [e async for e in agent.handle_message("s2", "How am I feeling today?")]
    assert "Facts the user told you earlier" not in (llm.system_prompts[-1] or "")


async def test_memory_failures_still_complete_chat(tmp_path: Path) -> None:
    db = Database(tmp_path / "companion.db")

    # 1) Failing embedder
    llm1 = _RecordingFakeLLM(chunks=["Still works."])
    agent1, _ = _make_agent(db, llm1, embedder=FakeEmbedder(fail=True))
    events1 = [e async for e in agent1.handle_message("s1", "I live in Chennai")]
    assert events1[-1]["type"] == "done"

    # 2) Broken MemoryStore raising on upsert/retrieve
    llm2 = _RecordingFakeLLM(chunks=["Fallback works."])
    broken_store = _BrokenMemoryStore(db=db, embedder=FakeEmbedder())
    agent2, _ = _make_agent(db, llm2, store=broken_store)
    events2 = [e async for e in agent2.handle_message("s2", "Where do I live?")]
    assert events2[-1]["type"] == "done"
    assert llm2.system_prompts[-1] == BASE_SYSTEM_PROMPT


async def test_reminders_and_questions_create_no_memories(tmp_path: Path) -> None:
    db_file = tmp_path / "companion.db"
    db = Database(db_file)
    llm = _RecordingFakeLLM(chunks=["I don't know yet."])
    agent, _ = _make_agent(db, llm)

    _ = [e async for e in agent.handle_message("s1", "Remind me to call Rahul at 6 PM")]
    events_q = [e async for e in agent.handle_message("s1", "What's my name?")]

    assert not any(e["type"] == "memory" for e in events_q)
    assert _count_memories(db_file) == 0


async def test_sensitive_input_rejected_and_not_stored(tmp_path: Path) -> None:
    db_file = tmp_path / "companion.db"
    db = Database(db_file)
    llm = _RecordingFakeLLM(chunks=["Okay."])
    agent, _ = _make_agent(db, llm)

    events = [e async for e in agent.handle_message("s1", "my password is hunter2")]
    mem_events = [e for e in events if e["type"] == "memory"]
    assert len(mem_events) == 1
    assert mem_events[0]["status"] == "rejected"
    assert _count_memories(db_file) == 0


async def test_sensitive_input_does_not_call_llm_fact_extractor(tmp_path: Path) -> None:
    class _RecordingLLMFactExtractor:
        def __init__(self) -> None:
            self.calls = 0

        async def extract(self, text: str) -> list:
            self.calls += 1
            return []

    db_file = tmp_path / "companion.db"
    db = Database(db_file)
    llm = _RecordingFakeLLM(chunks=["Okay."])
    am = ActionManager(db=db, execution_delay_s=0.5)
    mem_store = MemoryStore(db=db, embedder=FakeEmbedder())
    rec_extractor = _RecordingLLMFactExtractor()
    agent = AgentManager(
        db=db,
        llm=llm,
        action_manager=am,
        rule_parser=RuleIntentParser(),
        memory_store=mem_store,
        rule_fact_extractor=RuleFactExtractor(),
        llm_fact_extractor=rec_extractor,  # type: ignore[arg-type]
    )

    events = [e async for e in agent.handle_message("s1", "my password is hunter2")]
    mem_events = [e for e in events if e["type"] == "memory"]
    assert len(mem_events) == 1
    assert mem_events[0]["status"] == "rejected"
    assert rec_extractor.calls == 0
    assert _count_memories(db_file) == 0


def test_base_system_prompt_mentions_reminders() -> None:
    assert "reminder" in BASE_SYSTEM_PROMPT.lower()
