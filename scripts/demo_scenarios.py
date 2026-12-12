"""Terminal demo script showcasing Phase 4b actions and Phase 5b memory scenarios."""

from __future__ import annotations

import asyncio
from contextlib import closing
from pathlib import Path
import sqlite3
import sys
import time
from typing import Any

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from companion import llm_clients  # noqa: E402
from companion.action_manager import ActionManager  # noqa: E402
from companion.agent_manager import AgentManager  # noqa: E402
from companion.config import get_settings  # noqa: E402
from companion.database import Database  # noqa: E402
from companion.intent import RuleIntentParser  # noqa: E402
from companion.llm_clients import FakeLLM, LLMTransientError, OllamaClient  # noqa: E402
from companion.memory import Embedder, FakeEmbedder, MemoryStore, RuleFactExtractor  # noqa: E402
from companion.model_router import ModelRouter, RouterState  # noqa: E402

DEMO_DB_PATH = _PROJECT_ROOT / "data" / "demo.db"


class RecordingFakeLLM(FakeLLM):
    """FakeLLM that also records the `system` prompt passed to each `stream()` call."""

    def __init__(self, chunks: list[str], delay_s: float = 0.0) -> None:
        super().__init__(chunks=chunks, delay_s=delay_s)
        self.system_prompts: list[str | None] = []

    async def stream(
        self,
        messages: list[dict[str, str]],
        system: str | None = None,
    ):
        self.system_prompts.append(system)
        async for chunk in super().stream(messages, system=system):
            yield chunk


def _log(start: float, message: str) -> None:
    """Print a log line prefixed with elapsed seconds since `start`."""
    elapsed = time.perf_counter() - start
    print(f"[t={elapsed:5.2f}s] {message}")


def _print_actions_table(actions: list[dict[str, Any]]) -> None:
    """Print a formatted table of action rows (oldest first)."""
    ordered = sorted(actions, key=lambda row: int(row["id"]))
    header = f"{'id':>3} | {'ver':>3} | {'task':<16} | {'time':<5} | {'status':<10} | {'supersedes_id':>13}"
    print(header)
    print("-" * len(header))
    if not ordered:
        print("(no actions)")
        return
    for row in ordered:
        payload = row["payload"]
        sup = str(row["supersedes_id"]) if row["supersedes_id"] is not None else "-"
        print(
            f"{row['id']:>3} | {row['version']:>3} | {str(payload.get('task', '')):<16.16} | "
            f"{str(payload.get('time', '')):<5} | {row['status']:<10} | {sup:>13}"
        )


def _print_memories_table(db_path: Path) -> list[dict[str, Any]]:
    """Print all rows from the `memories` table ordered by id."""
    with closing(sqlite3.connect(db_path)) as conn:
        conn.row_factory = sqlite3.Row
        rows = [
            dict(r)
            for r in conn.execute(
                "SELECT id, mem_key, value, version, is_active, supersedes_id FROM memories ORDER BY id ASC"
            ).fetchall()
        ]
    header = f"{'id':>3} | {'key':<16} | {'value':<18} | {'ver':>3} | {'active':>6} | {'supersedes_id':>13}"
    print(header)
    print("-" * len(header))
    if not rows:
        print("(no memories)")
        return rows
    for row in rows:
        sup = str(row["supersedes_id"]) if row["supersedes_id"] is not None else "-"
        print(
            f"{row['id']:>3} | {str(row['mem_key']):<16.16} | {str(row['value']):<18.18} | "
            f"{row['version']:>3} | {row['is_active']:>6} | {sup:>13}"
        )
    return rows


def _extract_memory_block(system_prompt: str | None) -> str:
    """Return the injected memory block from a system prompt, or '(none)'."""
    if not system_prompt:
        return "(none)"
    marker = "Facts the user told you earlier"
    idx = system_prompt.find(marker)
    if idx == -1:
        return "(none)"
    return system_prompt[idx:]


def _cleanup_demo_db() -> None:
    """Delete data/demo.db and any SQLite sidecar files before starting."""
    for suffix in ("", "-wal", "-shm"):
        candidate = Path(f"{DEMO_DB_PATH}{suffix}")
        if candidate.exists():
            candidate.unlink()


async def _pick_embedder() -> tuple[Embedder, bool]:
    """Use real OllamaClient if reachable, otherwise FakeEmbedder."""
    try:
        settings = get_settings()
        host = settings.ollama_host
        chat_model = settings.ollama_chat_model
        embed_model = settings.ollama_embed_model
    except ValueError:
        host = "http://localhost:11434"
        chat_model = "qwen2.5:0.5b"
        embed_model = "nomic-embed-text"

    client = OllamaClient(host=host, chat_model=chat_model, embed_model=embed_model)
    if await client.is_available():
        print(f"Embedder: REAL OllamaClient ({embed_model} @ {host})")
        return client, True
    print("Embedder: FakeEmbedder (Ollama not reachable)")
    return FakeEmbedder(), False


async def scenario_a(start: float, agent: AgentManager, am: ActionManager) -> list[str]:
    """Scenario A: 6 PM -> 7 PM modification within the 3s pending window."""
    failures: list[str] = []
    session_id = "demo-a"
    print("\n=== Scenario A: 6 PM -> 7 PM ===")

    _log(start, "USER: Remind me to call Rahul at 6 PM")
    events1 = await agent.submit(session_id, "Remind me to call Rahul at 6 PM")
    reply1 = "".join(e["text"] for e in events1 if e["type"] == "token")
    _log(start, f"YUNO: {reply1}")

    await asyncio.sleep(1.5)
    _log(start, "USER: Actually, make that 7 PM")
    events2 = await agent.submit(session_id, "Actually, make that 7 PM")
    reply2 = "".join(e["text"] for e in events2 if e["type"] == "token")
    _log(start, f"YUNO: {reply2}")

    _log(start, "Waiting for 3s execution window to elapse...")
    await asyncio.sleep(3.2)
    executed = await asyncio.to_thread(am.run_due_actions)
    _log(start, f"SWEEP executed action IDs: {executed}")

    actions = am.list_actions(session_id)
    _print_actions_table(actions)

    by_ver = {int(a["version"]): a for a in actions}
    if len(actions) != 2:
        failures.append(f"Scenario A: expected 2 action rows, got {len(actions)}")
    if by_ver.get(1, {}).get("status") != "SUPERSEDED":
        failures.append("Scenario A: expected v1 status SUPERSEDED")
    if by_ver.get(2, {}).get("status") != "EXECUTED":
        failures.append("Scenario A: expected v2 status EXECUTED")
    if by_ver.get(2, {}).get("payload", {}).get("time") != "19:00":
        failures.append("Scenario A: expected v2 time 19:00")
    if executed != [by_ver.get(2, {}).get("id")]:
        failures.append(f"Scenario A: expected only v2 executed, got {executed}")
    return failures


async def scenario_b(start: float, am: ActionManager) -> list[str]:
    """Scenario B: 5 concurrent run_due_actions calls on one due action."""
    failures: list[str] = []
    session_id = "demo-b"
    print("\n=== Scenario B: Duplicate Execution Guard ===")

    created = await asyncio.to_thread(am.create_reminder, session_id, "submit report", "16:00", "req-b1")
    _log(start, f"Created reminder #{created['id']} (delay 3s)")
    await asyncio.sleep(3.2)

    _log(start, "Running 5 concurrent run_due_actions() sweeps...")
    batches = await asyncio.gather(*(asyncio.to_thread(am.run_due_actions) for _ in range(5)))
    all_executed = [aid for batch in batches for aid in batch]
    _log(start, f"Execution batches: {batches} -> total executions={len(all_executed)}")

    actions = am.list_actions(session_id)
    _print_actions_table(actions)

    if len(all_executed) != 1 or all_executed[0] != created["id"]:
        failures.append(f"Scenario B: expected exactly 1 execution of #{created['id']}, got {all_executed}")
    return failures


async def scenario_c(start: float, db: Database, am: ActionManager, rules: RuleIntentParser) -> list[str]:
    """Scenario C: Simultaneous chat messages ~0.2s apart on one session."""
    failures: list[str] = []
    session_id = "demo-c"
    print("\n=== Scenario C: Simultaneous Chat Messages ===")

    slow_llm = RecordingFakeLLM(chunks=["First ", "part ", "of ", "reply."], delay_s=0.15)
    chat_agent = AgentManager(
        db=db,
        llm=slow_llm,
        action_manager=am,
        rule_parser=rules,
    )

    async def send_first() -> list[dict[str, Any]]:
        _log(start, "USER #1: Tell me a story")
        return await chat_agent.submit(session_id, "Tell me a story")

    async def send_second() -> list[dict[str, Any]]:
        await asyncio.sleep(0.2)
        _log(start, "USER #2: Actually, just say hi")
        return await chat_agent.submit(session_id, "Actually, just say hi")

    events1, events2 = await asyncio.gather(send_first(), send_second())
    types1 = [e["type"] for e in events1]
    types2 = [e["type"] for e in events2]
    _log(start, f"Turn #1 events: {types1}")
    _log(start, f"Turn #2 events: {types2}")

    msgs = db.get_messages(session_id, include_discarded=True)
    assistant_msgs = [m for m in msgs if m["role"] == "assistant"]
    for idx, msg in enumerate(assistant_msgs, start=1):
        _log(start, f"Assistant msg #{idx} (id={msg['id']}): status={msg['status']} content={msg['content']!r}")

    _print_actions_table(am.list_actions(session_id))

    if len(assistant_msgs) != 2:
        failures.append(f"Scenario C: expected 2 assistant messages, got {len(assistant_msgs)}")
    else:
        if assistant_msgs[0]["status"] not in ("interrupted", "discarded"):
            failures.append(
                f"Scenario C: expected first assistant message interrupted/discarded, got {assistant_msgs[0]['status']}"
            )
        if assistant_msgs[1]["status"] != "complete":
            failures.append(
                f"Scenario C: expected second assistant message complete, got {assistant_msgs[1]['status']}"
            )
    if "stale" not in types1 and "cancelled" not in types1:
        failures.append(f"Scenario C: expected first submit cancelled or stale, got {types1}")
    if "done" not in types2:
        failures.append(f"Scenario C: expected second submit to finish with done, got {types2}")
    return failures


async def scenario_d(start: float, am: ActionManager) -> list[str]:
    """Scenario D: Safe retry with the same request_id returns the same action ID."""
    failures: list[str] = []
    session_id = "demo-d"
    print("\n=== Scenario D: Safe Retry (Idempotency) ===")

    _log(start, "Calling create_reminder twice with request_id='req-retry-1'")
    first = await asyncio.to_thread(am.create_reminder, session_id, "buy milk", "18:30", "req-retry-1")
    second = await asyncio.to_thread(am.create_reminder, session_id, "buy milk", "18:30", "req-retry-1")
    _log(start, f"First id={first['id']}, Second id={second['id']}")

    actions = am.list_actions(session_id)
    _print_actions_table(actions)

    if first["id"] != second["id"] or len(actions) != 1:
        failures.append(
            f"Scenario D: expected same id and 1 row, got ids=({first['id']}, {second['id']}) rows={len(actions)}"
        )
    return failures


def _build_memory_agent(
    db: Database,
    am: ActionManager,
    rules: RuleIntentParser,
    memory_store: MemoryStore,
    llm: RecordingFakeLLM,
    using_real_ollama: bool,
) -> AgentManager:
    min_score = 0.43 if using_real_ollama else 0.0
    return AgentManager(
        db=db,
        llm=llm,
        action_manager=am,
        rule_parser=rules,
        memory_store=memory_store,
        rule_fact_extractor=RuleFactExtractor(),
        memory_top_k=3,
        memory_min_score=min_score,
        memory_margin=0.10,
    )


async def scenario_e(
    start: float,
    mem_agent: AgentManager,
    llm: RecordingFakeLLM,
    using_real_ollama: bool,
) -> list[str]:
    """Scenario E: Remember facts in session A and retrieve in new session B."""
    failures: list[str] = []
    print("\n=== Scenario E: Remember Across Sessions ===")

    for msg in ("My name is Rajesh", "I live in Chennai", "I'm vegetarian"):
        _log(start, f"SESSION A USER: {msg}")
        events = await mem_agent.submit("mem-s-a", msg)
        mem_events = [e for e in events if e["type"] == "memory"]
        _log(start, f"Memory events: {mem_events}")

    _log(start, "SESSION B USER: Where do I live?")
    await mem_agent.submit("mem-s-b", "Where do I live?")
    block1 = _extract_memory_block(llm.system_prompts[-1])
    print(f"Injected memory block:\n{block1}")
    if "Chennai" not in block1:
        failures.append("Scenario E: expected 'Chennai' in injected block for 'Where do I live?'")

    _log(start, "SESSION B USER: Suggest a dinner spot for me")
    await mem_agent.submit("mem-s-b", "Suggest a dinner spot for me")
    block2 = _extract_memory_block(llm.system_prompts[-1])
    print(f"Injected memory block:\n{block2}")
    if using_real_ollama:
        if "vegetarian" not in block2:
            failures.append("Scenario E: expected 'vegetarian' in injected block for dinner query")
    else:
        print("SKIPPED: needs Ollama (dinner semantic match assertion)")

    _print_memories_table(mem_agent.db.db_path)
    return failures


async def scenario_f(
    start: float,
    mem_agent: AgentManager,
    memory_store: MemoryStore,
    llm: RecordingFakeLLM,
) -> list[str]:
    """Scenario F: Correction updates version chain and excludes outdated city."""
    failures: list[str] = []
    print("\n=== Scenario F: Correction (Chennai -> Bangalore) ===")

    _log(start, "SESSION C USER: Actually I moved to Bangalore")
    events = await mem_agent.submit("mem-s-c", "Actually I moved to Bangalore")
    mem_events = [e for e in events if e["type"] == "memory"]
    _log(start, f"Memory events: {mem_events}")
    if not any(
        e["status"] == "updated" and e["old_value"] == "Chennai" and e["new_value"] == "Bangalore"
        for e in mem_events
    ):
        failures.append(f"Scenario F: expected updated Chennai -> Bangalore event, got {mem_events}")

    _log(start, "SESSION D USER: Where do I live?")
    await mem_agent.submit("mem-s-d", "Where do I live?")
    block1 = _extract_memory_block(llm.system_prompts[-1])
    print(f"Injected memory block:\n{block1}")
    if "Bangalore" not in block1 or "Chennai" in block1:
        failures.append("Scenario F: expected Bangalore and NOT Chennai for 'Where do I live?'")

    _log(start, "SESSION D USER: Chennai")
    await mem_agent.submit("mem-s-d", "Chennai")
    block2 = _extract_memory_block(llm.system_prompts[-1])
    print(f"Injected memory block for 'Chennai':\n{block2}")
    if "Chennai" in block2:
        failures.append("Scenario F: outdated 'Chennai' appeared when querying 'Chennai'")

    chain = memory_store.history("city")
    print("City version chain (newest first):")
    for row in chain:
        print(
            f"  id={row['id']} v{row['version']} value={row['value']} "
            f"is_active={row['is_active']} supersedes_id={row['supersedes_id']}"
        )
    _print_memories_table(mem_agent.db.db_path)
    return failures


async def scenario_g(
    start: float,
    mem_agent: AgentManager,
    llm: RecordingFakeLLM,
) -> list[str]:
    """Scenario G: Temporary state is not saved; persistent fact is saved."""
    failures: list[str] = []
    print("\n=== Scenario G: Temporary vs Persistent ===")

    _log(start, "SESSION E USER: I'm really tired today and in a hurry")
    events1 = await mem_agent.submit("mem-s-e", "I'm really tired today and in a hurry")
    mem_events1 = [e for e in events1 if e["type"] == "memory"]
    _log(start, f"Memory events: {mem_events1}")
    if not any(e["status"] == "temporary" for e in mem_events1):
        failures.append(f"Scenario G: expected temporary event, got {mem_events1}")

    _log(start, "SESSION E USER: My sister's name is Priya")
    events2 = await mem_agent.submit("mem-s-e", "My sister's name is Priya")
    mem_events2 = [e for e in events2 if e["type"] == "memory"]
    _log(start, f"Memory events: {mem_events2}")
    if not any(e["status"] == "created" and e["key"] == "sister_name" for e in mem_events2):
        failures.append(f"Scenario G: expected created sister_name event, got {mem_events2}")

    _log(start, "SESSION F USER: Who is my sister?")
    await mem_agent.submit("mem-s-f", "Who is my sister?")
    block = _extract_memory_block(llm.system_prompts[-1])
    print(f"Injected memory block:\n{block}")
    if "Priya" not in block or "tired" in block.lower() or "hurry" in block.lower():
        failures.append("Scenario G: expected Priya and no tired/hurry in injected block")

    _print_memories_table(mem_agent.db.db_path)
    return failures


async def scenario_h(
    start: float,
    mem_agent: AgentManager,
    llm: RecordingFakeLLM,
) -> list[str]:
    """Scenario H: Forget deactivates city memory across sessions."""
    failures: list[str] = []
    print("\n=== Scenario H: Forget Memory ===")

    _log(start, "SESSION G USER: forget where I live")
    events = await mem_agent.submit("mem-s-g", "forget where I live")
    mem_events = [e for e in events if e["type"] == "memory"]
    _log(start, f"Memory events: {mem_events}")
    if not any(e["status"] == "forgotten" and e["key"] == "city" for e in mem_events):
        failures.append(f"Scenario H: expected forgotten city event, got {mem_events}")

    _log(start, "SESSION H USER: Where do I live?")
    await mem_agent.submit("mem-s-h", "Where do I live?")
    block = _extract_memory_block(llm.system_prompts[-1])
    print(f"Injected memory block:\n{block}")
    if "Bangalore" in block or "lives in" in block:
        failures.append("Scenario H: city memory still appeared after forget")

    _print_memories_table(mem_agent.db.db_path)
    return failures


async def scenario_i(start: float) -> list[str]:
    """Scenario I: Routing decisions (route + reason) for 8 sample messages."""
    failures: list[str] = []
    print("\n=== Scenario I: Routing Decisions ===")
    local = FakeLLM(chunks=["ok"], name="local-fake")
    cloud = FakeLLM(chunks=["ok"], name="cloud-fake")
    router = ModelRouter(local=local, cloud=cloud, state=RouterState())

    samples = [
        ("hi", False, "local"),
        ("thanks!", False, "local"),
        ("What is the capital of France?", False, "cloud"),
        ("Explain how a transformer works", False, "cloud"),
        ("Write a function to reverse a list", False, "cloud"),
        ("my password is hunter2", True, "local"),
        ("my api key is sk-123 and explain RSA", True, "local"),
        ("see you later", False, "local"),
    ]
    for text, sensitive, expected in samples:
        d = router.decide(text, sensitive=sensitive)
        _log(start, f"INPUT={text!r} sensitive={sensitive} -> route={d.route} reason={d.reason!r}")
        if d.route != expected:
            failures.append(f"Scenario I: {text!r} expected {expected}, got {d.route}")
    return failures


async def scenario_j(start: float, db: Database, am: ActionManager, rules: RuleIntentParser) -> list[str]:
    """Scenario J: Cloud outage fallback, breaker open, and half-open trial recovery."""
    failures: list[str] = []
    print("\n=== Scenario J: Cloud Outage & Circuit Breaker ===")

    class _DemoClock:
        def __init__(self) -> None:
            self.now = 100.0

        def __call__(self) -> float:
            return self.now

    clock = _DemoClock()
    state = RouterState(failure_threshold=3, cooldown_s=30.0, clock=clock)
    local = FakeLLM(chunks=["Local fallback reply."], name="local-fake")
    cloud = FakeLLM(chunks=["Cloud recovered!"], fail_times=9, fail_with=LLMTransientError, name="cloud-fake")
    router = ModelRouter(local=local, cloud=cloud, state=state)
    routed_agent = AgentManager(db=db, llm=cloud, action_manager=am, rule_parser=rules, router=router)

    orig_retry = llm_clients.stream_with_retry
    llm_clients.stream_with_retry = lambda make_stream, **kw: orig_retry(
        make_stream,
        max_retries=kw.get("max_retries", 2),
        base_delay=0.001,
    )
    try:
        for idx in range(1, 4):
            events = await routed_agent.submit("demo-j", f"Explain topic {idx}")
            final_r = [e for e in events if e["type"] == "route" and e.get("final")][-1]
            _log(start, f"Request #{idx}: final_route={final_r['route']} notice={final_r['notice']!r}")
            if final_r["route"] != "local" or not final_r["notice"]:
                failures.append(f"Scenario J: request #{idx} did not fall back with notice")

        _log(start, f"Breaker state={state.cloud_breaker.state}, cloud.calls={cloud.calls}")
        if state.cloud_breaker.state != "open":
            failures.append(f"Scenario J: expected breaker open, got {state.cloud_breaker.state}")

        calls_before = cloud.calls
        events4 = await routed_agent.submit("demo-j", "Explain topic 4")
        calls_after = cloud.calls
        _log(start, f"Request #4 (open breaker): cloud.calls before={calls_before} after={calls_after}")
        if calls_after != calls_before:
            failures.append("Scenario J: 4th request should not call cloud while breaker is open")
        if not any(e["type"] == "done" for e in events4):
            failures.append("Scenario J: 4th request did not complete locally")

        clock.now += 31.0
        _log(start, f"Advanced clock past cooldown -> breaker state={state.cloud_breaker.state}")
        events5 = await routed_agent.submit("demo-j", "Explain topic 5")
        final_r5 = [e for e in events5 if e["type"] == "route" and e.get("final")][-1]
        _log(start, f"Half-open trial: final_route={final_r5['route']} breaker={state.cloud_breaker.state}")
        if final_r5["route"] != "cloud" or state.cloud_breaker.state != "closed":
            failures.append("Scenario J: half-open trial did not recover to closed cloud route")
    finally:
        llm_clients.stream_with_retry = orig_retry

    return failures


async def scenario_k(start: float, db: Database, am: ActionManager, rules: RuleIntentParser) -> list[str]:
    """Scenario K: Privacy enforcement when local is unavailable vs available."""
    failures: list[str] = []
    print("\n=== Scenario K: Privacy Guard ===")

    local_down = FakeLLM(chunks=["Unused"], name="local-fake", available=False)
    cloud = FakeLLM(chunks=["Cloud"], name="cloud-fake")
    router_down = ModelRouter(local=local_down, cloud=cloud, state=RouterState())
    agent_down = AgentManager(db=db, llm=cloud, action_manager=am, rule_parser=rules, router=router_down)

    ev_down = await agent_down.submit("demo-k1", "my password is hunter2")
    _log(start, f"Local unavailable events: {[e['type'] for e in ev_down]}, cloud.calls={cloud.calls}")
    if cloud.calls != 0 or not any(e["type"] == "error" for e in ev_down):
        failures.append("Scenario K: expected privacy block error with cloud.calls == 0")

    local_up = FakeLLM(chunks=["Answered safely locally."], name="local-fake", available=True)
    router_up = ModelRouter(local=local_up, cloud=cloud, state=RouterState())
    agent_up = AgentManager(db=db, llm=cloud, action_manager=am, rule_parser=rules, router=router_up)

    ev_up = await agent_up.submit("demo-k2", "my password is hunter2")
    _log(start, f"Local available events: {[e['type'] for e in ev_up]}, cloud.calls={cloud.calls}")
    if cloud.calls != 0 or not any(e["type"] == "done" for e in ev_up):
        failures.append("Scenario K: expected local completion with cloud.calls == 0")

    return failures


async def main() -> int:
    """Run all demo scenarios A-K and return 0 on success or 1 on any failure."""
    _cleanup_demo_db()
    start = time.perf_counter()

    db = Database(DEMO_DB_PATH)
    am = ActionManager(db=db, execution_delay_s=3.0)
    rules = RuleIntentParser()
    fake_llm = RecordingFakeLLM(chunks=["Sure, ", "here you go."])
    agent = AgentManager(
        db=db,
        llm=fake_llm,
        action_manager=am,
        rule_parser=rules,
    )

    embedder, using_real_ollama = await _pick_embedder()
    memory_store = MemoryStore(db=db, embedder=embedder, user_id="demo_user")
    mem_llm = RecordingFakeLLM(chunks=["Got it."])
    mem_agent = _build_memory_agent(db, am, rules, memory_store, mem_llm, using_real_ollama)

    all_failures: list[str] = []
    all_failures.extend(await scenario_a(start, agent, am))
    all_failures.extend(await scenario_b(start, am))
    all_failures.extend(await scenario_c(start, db, am, rules))
    all_failures.extend(await scenario_d(start, am))
    all_failures.extend(await scenario_e(start, mem_agent, mem_llm, using_real_ollama))
    all_failures.extend(await scenario_f(start, mem_agent, memory_store, mem_llm))
    all_failures.extend(await scenario_g(start, mem_agent, mem_llm))
    all_failures.extend(await scenario_h(start, mem_agent, mem_llm))
    all_failures.extend(await scenario_i(start))
    all_failures.extend(await scenario_j(start, db, am, rules))
    all_failures.extend(await scenario_k(start, db, am, rules))

    print()
    if all_failures:
        print("DEMO FAILED:")
        for item in all_failures:
            print(f" - {item}")
        return 1

    print("ALL SCENARIOS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
