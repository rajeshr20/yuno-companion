"""Thin Streamlit UI entrypoint for the AI companion prototype."""

from __future__ import annotations

import asyncio
import uuid

import streamlit as st

from companion.action_manager import ActionManager
from companion.agent_manager import BASE_SYSTEM_PROMPT, AgentManager, format_time_12h
from companion.config import Settings, get_settings
from companion.database import Database
from companion.intent import LLMIntentParser, RuleIntentParser
from companion.llm_clients import GeminiClient, OllamaClient
from companion.memory import LLMFactExtractor, MemoryStore, RuleFactExtractor
from companion.model_router import ModelRouter, RouterState

_STATUS_MARKERS = {
    "PENDING": "🟡",
    "EXECUTED": "🟢",
    "SUPERSEDED": "⚪",
    "CANCELLED": "🔴",
}

st.set_page_config(page_title="YUNO Companion")


@st.cache_resource
def get_cached_settings() -> Settings:
    """Load and cache validated application settings."""
    return get_settings()


@st.cache_resource
def get_cached_database(db_path: str) -> Database:
    """Initialize and cache the SQLite database wrapper."""
    return Database(db_path)


@st.cache_resource
def get_cached_action_manager(db_path: str, execution_delay_s: float) -> ActionManager:
    """Initialize and cache the ActionManager backed by the cached Database."""
    db = get_cached_database(db_path)
    return ActionManager(db=db, execution_delay_s=execution_delay_s)


@st.cache_resource
def get_cached_rule_parser() -> RuleIntentParser:
    """Initialize and cache the deterministic RuleIntentParser."""
    return RuleIntentParser()


@st.cache_resource
def get_cached_rule_fact_extractor() -> RuleFactExtractor:
    """Initialize and cache the deterministic RuleFactExtractor."""
    return RuleFactExtractor()


@st.cache_resource
def get_cached_router_state(
    failure_threshold: int,
    cooldown_s: float,
    local_health_ttl_s: float,
) -> RouterState:
    """Initialize and cache the process-wide RouterState."""
    return RouterState(
        failure_threshold=failure_threshold,
        cooldown_s=cooldown_s,
        local_health_ttl_s=local_health_ttl_s,
    )


def _get_or_init_session_id(db: Database) -> str:
    """Return the active session ID from Streamlit session state, or initialize one."""
    if "session_id" not in st.session_state:
        latest = db.get_latest_session_id()
        st.session_state.session_id = latest if latest is not None else uuid.uuid4().hex
    return str(st.session_state.session_id)


@st.fragment(run_every=2)
def render_reminders_panel(action_manager: ActionManager, session_id: str) -> None:
    """Periodically sweep due actions and render the session's reminder history."""
    st.subheader("Reminders")
    action_manager.run_due_actions()
    rows = action_manager.list_actions(session_id)
    if not rows:
        st.caption("No reminders yet.")
        return

    for row in rows:
        status = row["status"]
        marker = _STATUS_MARKERS.get(status, "")
        payload = row["payload"]
        time_12h = format_time_12h(str(payload.get("time", "")))
        line = f"#{row['id']} v{row['version']}  {payload.get('task', '')} @ {time_12h}  {status}"
        if status == "SUPERSEDED":
            st.markdown(f"{marker} ~~{line}~~")
        else:
            st.markdown(f"{marker} {line}")


def render_memory_panel(memory_store: MemoryStore) -> None:
    """Render active memories and superseded version history in the sidebar."""
    st.subheader("Memory")
    st.caption(f"User: {memory_store.user_id}")
    active = memory_store.list_active()
    if not active:
        st.caption("No saved memories yet.")
    else:
        for item in active:
            st.markdown(f"- {item['mem_key']}: {item['value']} (v{item['version']})")

    superseded: list[dict] = []
    for item in active:
        for hist_row in memory_store.history(item["mem_key"]):
            if hist_row["is_active"] == 0:
                superseded.append(hist_row)
    superseded.sort(key=lambda r: int(r["id"]), reverse=True)

    with st.expander("History"):
        if not superseded:
            st.caption("No superseded versions.")
        else:
            for row in superseded:
                st.markdown(f"~~{row['mem_key']}: {row['value']} (v{row['version']})~~")


def render_router_panel(router_state: RouterState) -> None:
    """Render cloud circuit breaker state, quota status, and route counters in the sidebar."""
    st.subheader("Router")
    status = router_state.cloud_status()
    st.caption(f"Cloud breaker: {status['state']} ({status['reason']})")
    if status["reset_at"] is not None and status["state"] != "closed":
        st.warning(f"Cloud quota exhausted - resets around {status['reset_at'].strftime('%H:%M')}")
        st.caption("Answering from the local model while cloud quota is exhausted.")
    st.caption(
        f"Requests: local={router_state.requests.get('local', 0)}, "
        f"cloud={router_state.requests.get('cloud', 0)}"
    )
    st.caption(
        f"Fallbacks: cloud->local={router_state.fallbacks.get('cloud', 0)}, "
        f"local->cloud={router_state.fallbacks.get('local', 0)}"
    )


def main() -> None:
    """Render the Streamlit chat interface."""
    settings = get_cached_settings()
    db = get_cached_database(str(settings.db_path))
    action_manager = get_cached_action_manager(str(settings.db_path), settings.action_delay_s)
    rule_parser = get_cached_rule_parser()
    rule_fact_extractor = get_cached_rule_fact_extractor()
    router_state = get_cached_router_state(
        settings.breaker_failure_threshold,
        settings.breaker_cooldown_s,
        settings.local_health_ttl_s,
    )
    session_id = _get_or_init_session_id(db)

    local_client = OllamaClient(
        host=settings.ollama_host,
        chat_model=settings.ollama_chat_model,
        embed_model=settings.ollama_embed_model,
    )
    memory_store = MemoryStore(db=db, embedder=local_client, user_id=settings.user_id)

    with st.sidebar:
        st.caption(f"Session: {session_id[:8]}")
        if st.button("New session"):
            st.session_state.session_id = uuid.uuid4().hex
            st.rerun()
        st.caption(f"Cloud model: {settings.gemini_model}")
        st.caption(f"Local model: {settings.ollama_chat_model}")
        simulate_cloud_outage = st.checkbox("Simulate cloud outage (demo)", value=False)
        st.divider()
        render_router_panel(router_state)
        st.divider()
        render_reminders_panel(action_manager, session_id)
        st.divider()
        render_memory_panel(memory_store)

    st.title("YUNO Companion")

    history = db.get_messages(session_id, limit=50)
    for msg in history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                if msg.get("model_used"):
                    st.caption(f"model: {msg['model_used']}")
                if msg["status"] == "interrupted":
                    st.caption("interrupted")

    if "pending_error" in st.session_state:
        st.error(st.session_state.pop("pending_error"))

    prompt = st.chat_input("Ask YUNO anything...")
    if not prompt:
        return

    with st.chat_message("user"):
        st.markdown(prompt)

    # Create GeminiClient per run because async SDK clients are bound to the active event loop.
    if settings.router_enabled:
        cloud_llm = GeminiClient(
            api_key=settings.gemini_api_key,
            model=settings.gemini_model,
            first_chunk_timeout_s=settings.cloud_first_chunk_timeout_s,
            max_retries=settings.cloud_max_retries,
        )
        router: ModelRouter | None = ModelRouter(
            local=local_client,
            cloud=cloud_llm,
            state=router_state,
            max_local_words=settings.router_max_local_words,
            complexity_threshold=settings.router_complexity_threshold,
        )
    else:
        cloud_llm = GeminiClient(
            api_key=settings.gemini_api_key,
            model=settings.gemini_model,
        )
        router = None

    llm_parser = LLMIntentParser(llm=cloud_llm)
    llm_fact_extractor = LLMFactExtractor(llm=cloud_llm)
    agent = AgentManager(
        db=db,
        llm=cloud_llm,
        system_prompt=BASE_SYSTEM_PROMPT,
        action_manager=action_manager,
        rule_parser=rule_parser,
        llm_parser=llm_parser,
        memory_store=memory_store,
        rule_fact_extractor=rule_fact_extractor,
        llm_fact_extractor=llm_fact_extractor,
        memory_top_k=settings.memory_top_k,
        memory_min_score=settings.memory_min_score,
        memory_margin=settings.memory_margin,
        router=router,
    )

    with st.chat_message("assistant"):
        st.button("Stop")
        placeholder = st.empty()

        async def consume() -> str | None:
            full_text = ""
            route_reason = ""
            async for event in agent.handle_message(
                session_id,
                prompt,
                simulate_cloud_outage=simulate_cloud_outage,
            ):
                event_type = event.get("type")
                if event_type == "token":
                    full_text += event["text"]
                    placeholder.markdown(full_text)
                elif event_type == "route":
                    if not event.get("final"):
                        route_reason = str(event.get("reason", ""))
                    else:
                        final_route = event.get("route", "")
                        model_name = event.get("model") or ""
                        icon = "⚡" if final_route == "local" else "☁️"
                        st.caption(f"{icon} {final_route} · {model_name} · {route_reason}")
                        if event.get("notice"):
                            st.warning(event["notice"])
                elif event_type == "memory":
                    status = event.get("status")
                    key = event.get("key", "")
                    if status == "created":
                        st.caption(f"Remembered: {key} = {event.get('new_value', '')}")
                    elif status == "updated":
                        st.caption(
                            f"Updated: {key}: {event.get('old_value', '')} -> {event.get('new_value', '')}"
                        )
                    elif status == "temporary":
                        st.caption("Temporary, not saved")
                    elif status == "rejected":
                        st.caption("Not saved (looks sensitive)")
                    elif status == "forgotten":
                        st.caption(f"Forgot: {key}")
                elif event_type == "action":
                    action_data = event.get("action", {})
                    if action_data.get("ok"):
                        payload = action_data.get("payload", {})
                        time_12h = format_time_12h(str(payload.get("time", "")))
                        st.success(
                            f"Action #{action_data.get('id')} v{action_data.get('version')}: "
                            f"{payload.get('task', '')} @ {time_12h} ({action_data.get('status')})"
                        )
                    else:
                        st.warning(f"Action failed: {action_data.get('reason', 'unknown error')}")
                elif event_type == "stale":
                    st.info("Response discarded because a newer message was sent.")
                    return "stale"
                elif event_type == "done":
                    return "done"
                elif event_type == "error":
                    st.error(event["message"])
                    st.info("Reloading conversation from database...")
                    st.session_state.pending_error = event["message"]
                    return "error"
            return None

        outcome = asyncio.run(consume())
        if outcome in ("done", "error"):
            st.rerun()


if __name__ == "__main__":
    main()
