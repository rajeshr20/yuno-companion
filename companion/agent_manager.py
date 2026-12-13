"""Core conversation orchestrator handling persistence, actions, intent parsing, and streaming."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable
from datetime import datetime, timezone
import logging
import re
import time
from typing import Any
import uuid

from companion.action_manager import ActionManager
from companion.database import Database
from companion.intent import (
    Intent,
    LLMIntentParser,
    RuleIntentParser,
    parse_intent,
)
from companion.llm_clients import LLMClient, LLMError
from companion.memory import (
    LLMFactExtractor,
    MemoryStore,
    RuleFactExtractor,
    extract_facts,
    fact_to_sentence,
    is_sensitive,
)
from companion.model_router import ModelRouter, PrivacyBlockedError, RouteDecision

logger = logging.getLogger(__name__)

MAX_USER_TEXT_LENGTH = 4000
_FLUSH_INTERVAL_S = 0.3
_PENDING_REMINDER_TTL_S = 300.0
_PENDING_QUESTION_START_RE = re.compile(
    r"^(?:what|where|who|when|how|do|does|can|could|is|are|why|which)\b",
    re.IGNORECASE,
)

_HALLUCINATED_ACTION_RE = re.compile(
    r"(?:(?:reminder|alarm)s?\s+(?:is\s+|has\s+been\s+)?(?:set|created|updated|scheduled|changed|cancelled|canceled)|"
    r"i(?:'|\s?ha)ve\s+(?:set|updated|scheduled|changed|cancelled|created)|"
    r"will\s+be\s+confirmed\s+in|"
    r"done!?\s+i'?ve)",
    re.IGNORECASE,
)
_SAFE_NO_ACTION_REPLY = (
    "I haven't set or changed any reminder. To set one, say for example: "
    "'Remind me to call Rahul at 6 PM'."
)

BASE_SYSTEM_PROMPT = (
    "You are YUNO, a helpful, concise, and friendly AI companion.\n"
    "- You cannot set, change or cancel reminders yourself. Never say you did. "
    "Reminders are handled by a separate system.\n"
    "- When the user wants a reminder, they can just say e.g. \"remind me to call Rahul at 6 PM\". "
    "If no time is given, ask for the time instead of saying you cannot set reminders.\n"
    "- The app remembers lasting personal facts the user states and can forget them on "
    'request (e.g. "forget my city").\n'
    "- Momentary states (such as being tired, busy, or something only true today) are "
    "temporary and are not saved.\n"
    "- When the user corrects a previously stated fact, the newest statement always wins."
)


def format_time_12h(time_str: str) -> str:
    """Format a 24-hour 'HH:MM' string as 12-hour time (e.g. '18:00' -> '6:00 PM')."""
    try:
        hour_str, minute_str = time_str.strip().split(":", 1)
        hour = int(hour_str)
        minute = int(minute_str)
        if not (0 <= hour <= 23 and 0 <= minute <= 59):
            return time_str
        meridiem = "AM" if hour < 12 else "PM"
        hour_12 = hour % 12 or 12
        return f"{hour_12}:{minute:02d} {meridiem}"
    except (ValueError, AttributeError):
        return time_str


def _format_delay_seconds(delay_s: float) -> str:
    """Format execution delay seconds cleanly without trailing '.0' for whole numbers."""
    if delay_s == int(delay_s):
        return str(int(delay_s))
    return f"{delay_s:g}"


class AgentManager:
    """Coordinates user turns, DB persistence, reminder actions, and streamed responses."""

    def __init__(
        self,
        db: Database,
        llm: LLMClient,
        system_prompt: str | None = None,
        context_limit: int = 20,
        action_manager: ActionManager | None = None,
        rule_parser: RuleIntentParser | None = None,
        llm_parser: LLMIntentParser | None = None,
        memory_store: MemoryStore | None = None,
        rule_fact_extractor: RuleFactExtractor | None = None,
        llm_fact_extractor: LLMFactExtractor | None = None,
        memory_top_k: int = 3,
        memory_min_score: float = 0.43,
        memory_margin: float = 0.10,
        router: ModelRouter | None = None,
        utc_now: Callable[[], datetime] | None = None,
    ) -> None:
        """Initialize the AgentManager with persistence, LLM, actions, memory, and router."""
        self.db = db
        self.llm = llm
        self.system_prompt = system_prompt if system_prompt is not None else BASE_SYSTEM_PROMPT
        self.context_limit = context_limit
        self.action_manager = action_manager if action_manager is not None else ActionManager(db)
        self.rule_parser = rule_parser if rule_parser is not None else RuleIntentParser()
        self.llm_parser = llm_parser
        self.memory_store = memory_store
        self.rule_fact_extractor = (
            rule_fact_extractor if rule_fact_extractor is not None else RuleFactExtractor()
        )
        self.llm_fact_extractor = llm_fact_extractor
        self.memory_top_k = memory_top_k
        self.memory_min_score = memory_min_score
        self.memory_margin = memory_margin
        self.router = router
        self._utc_now = utc_now if utc_now is not None else (lambda: datetime.now(timezone.utc))
        self._inflight: dict[str, asyncio.Task[list[dict[str, Any]]]] = {}

    async def _build_context(self, session_id: str) -> list[dict[str, str]]:
        """Load the recent conversation context, excluding interrupted or discarded replies."""
        rows = await asyncio.to_thread(
            self.db.get_messages,
            session_id,
            self.context_limit,
            statuses=["complete"],
        )
        return [
            {"role": row["role"], "content": row["content"]}
            for row in rows
            if row["role"] == "user" or (row["role"] == "assistant" and row["status"] == "complete")
        ]

    async def _execute_action_intent(
        self,
        session_id: str,
        request_id: str,
        intent: Intent,
        active_reminders: list[dict[str, Any]],
    ) -> tuple[dict[str, Any], str]:
        """Execute a reminder action intent via ActionManager and build a deterministic reply."""
        if intent.kind == "create_reminder":
            if not intent.task or not intent.time:
                result: dict[str, Any] = {"ok": False, "reason": "missing task or time"}
                return result, f"I couldn't change that reminder ({result['reason']})."

            result = await asyncio.to_thread(
                self.action_manager.create_reminder,
                session_id,
                intent.task,
                intent.time,
                request_id,
            )
            if result.get("ok"):
                payload = result["payload"]
                time_12h = format_time_12h(payload["time"])
                delay_str = _format_delay_seconds(self.action_manager.execution_delay_s)
                reply = (
                    f"Reminder set: {payload['task']} at {time_12h}. "
                    f"It will be confirmed in {delay_str} seconds; you can still change it."
                )
                return result, reply
            return result, f"I couldn't change that reminder ({result.get('reason', 'unknown error')})."

        if intent.kind == "modify_reminder":
            target_id = intent.target_action_id
            if target_id is None and active_reminders:
                target_id = int(max(active_reminders, key=lambda r: int(r["id"]))["id"])
            changes: dict[str, Any] = {}
            if intent.time:
                changes["time"] = intent.time
            if intent.task:
                changes["task"] = intent.task

            if target_id is None or not changes:
                result = {"ok": False, "reason": "no active reminder or changes specified"}
                return result, f"I couldn't change that reminder ({result['reason']})."

            old_row = next((r for r in active_reminders if int(r["id"]) == target_id), None)
            old_time_12h = (
                format_time_12h(old_row["payload"]["time"])
                if old_row is not None and "time" in old_row.get("payload", {})
                else None
            )

            result = await asyncio.to_thread(
                self.action_manager.modify_reminder,
                session_id,
                target_id,
                changes,
                request_id,
            )
            if result.get("ok"):
                payload = result["payload"]
                new_time_12h = format_time_12h(payload["time"])
                if old_time_12h is not None:
                    reply = (
                        f"Updated: {payload['task']} is now at {new_time_12h}. "
                        f"The {old_time_12h} reminder was replaced."
                    )
                else:
                    reply = f"Updated: {payload['task']} is now at {new_time_12h}."
                return result, reply
            return result, f"I couldn't change that reminder ({result.get('reason', 'unknown error')})."

        if intent.kind == "cancel_reminder":
            target_id = intent.target_action_id
            if target_id is None and active_reminders:
                target_id = int(max(active_reminders, key=lambda r: int(r["id"]))["id"])
            if target_id is None:
                result = {"ok": False, "reason": "no active reminder to cancel"}
                return result, f"I couldn't change that reminder ({result['reason']})."

            result = await asyncio.to_thread(
                self.action_manager.cancel_reminder,
                session_id,
                target_id,
                request_id,
            )
            if result.get("ok"):
                payload = result.get("payload", {})
                task_str = payload.get("task", "reminder")
                time_12h = format_time_12h(payload.get("time", "")) if payload.get("time") else ""
                if time_12h:
                    return result, f"Cancelled: {task_str} at {time_12h}."
                return result, f"Cancelled: {task_str}."
            return result, f"I couldn't change that reminder ({result.get('reason', 'unknown error')})."

        result = {"ok": False, "reason": f"unsupported intent {intent.kind}"}
        return result, f"I couldn't change that reminder ({result['reason']})."

    async def handle_message(
        self,
        session_id: str,
        user_text: str,
        *,
        simulate_cloud_outage: bool = False,
    ) -> AsyncIterator[dict[str, Any]]:
        """Process one user message and yield `token`, `route`, `memory`, `action`, `stale`, `done`, or `error` events."""
        if not isinstance(user_text, str):
            yield {"type": "error", "message": "Please enter a valid text message."}
            return

        cleaned_text = user_text.strip()
        if not cleaned_text:
            yield {"type": "error", "message": "Message cannot be empty."}
            return
        if len(cleaned_text) > MAX_USER_TEXT_LENGTH:
            yield {
                "type": "error",
                "message": f"Message is too long (maximum {MAX_USER_TEXT_LENGTH} characters).",
            }
            return

        start = time.perf_counter()
        await asyncio.to_thread(self.db.create_session, session_id)
        seq = await asyncio.to_thread(self.db.next_seq, session_id)
        await asyncio.to_thread(self.action_manager.run_due_actions)

        request_id = uuid.uuid4().hex
        await asyncio.to_thread(
            self.db.add_message,
            session_id,
            "user",
            cleaned_text,
            "complete",
            request_id,
        )

        sensitive = is_sensitive(cleaned_text)
        cloud_ok = True if self.router is None else self.router.cloud_available()
        active_reminders = await asyncio.to_thread(self.action_manager.active_reminders, session_id)

        pending = await asyncio.to_thread(self.db.get_pending_reminder, session_id)
        if pending is not None:
            await asyncio.to_thread(self.db.clear_pending_reminder, session_id)
            try:
                created_dt = datetime.fromisoformat(pending["created_at"])
                age_s = (self._utc_now() - created_dt).total_seconds()
            except ValueError:
                age_s = _PENDING_REMINDER_TTL_S + 1.0

            rule_check = self.rule_parser.parse(cleaned_text, active_reminders)
            is_q_or_cmd = (
                cleaned_text.endswith("?")
                or bool(_PENDING_QUESTION_START_RE.match(cleaned_text))
                or (rule_check is not None and rule_check.kind != "chat")
            )
            if 0.0 <= age_s <= _PENDING_REMINDER_TTL_S and not is_q_or_cmd and len(cleaned_text.split()) <= 8:
                pending_intent = Intent(
                    kind="create_reminder",
                    task=cleaned_text,
                    time=pending["time"],
                    confidence=0.95,
                )
                result, reply_text = await self._execute_action_intent(
                    session_id,
                    request_id,
                    pending_intent,
                    active_reminders,
                )
                assistant_msg_id = await asyncio.to_thread(
                    self.db.add_message,
                    session_id,
                    "assistant",
                    reply_text,
                    "complete",
                    request_id,
                    "action",
                )
                yield {"type": "token", "text": reply_text}
                yield {"type": "action", "action": result}
                latency_ms = (time.perf_counter() - start) * 1000.0
                outcome = "action_ok" if result.get("ok") else "action_failed"
                error_msg = None if result.get("ok") else str(result.get("reason", "unknown error"))
                await asyncio.to_thread(
                    self.db.log_request,
                    request_id,
                    session_id,
                    seq,
                    "action",
                    "action",
                    latency_ms,
                    outcome,
                    error_msg,
                )
                yield {
                    "type": "done",
                    "message_id": assistant_msg_id,
                    "model": "action",
                    "latency_ms": latency_ms,
                }
                return

        intent = await parse_intent(
            cleaned_text,
            active_reminders,
            self.rule_parser,
            None if (sensitive or not cloud_ok) else self.llm_parser,
        )

        if intent.kind == "clarify":
            if intent.time is not None:
                await asyncio.to_thread(
                    self.db.set_pending_reminder,
                    session_id,
                    intent.time,
                    self._utc_now().isoformat(),
                )
            reply_text = intent.clarification or "What should I remind you about?"
            assistant_msg_id = await asyncio.to_thread(
                self.db.add_message,
                session_id,
                "assistant",
                reply_text,
                "complete",
                request_id,
                "action",
            )
            yield {"type": "token", "text": reply_text}
            latency_ms = (time.perf_counter() - start) * 1000.0
            await asyncio.to_thread(
                self.db.log_request,
                request_id,
                session_id,
                seq,
                "action",
                "action",
                latency_ms,
                "clarify",
                None,
            )
            yield {
                "type": "done",
                "message_id": assistant_msg_id,
                "model": "action",
                "latency_ms": latency_ms,
            }
            return

        if intent.kind in ("create_reminder", "modify_reminder", "cancel_reminder"):
            result, reply_text = await self._execute_action_intent(
                session_id,
                request_id,
                intent,
                active_reminders,
            )
            assistant_msg_id = await asyncio.to_thread(
                self.db.add_message,
                session_id,
                "assistant",
                reply_text,
                "complete",
                request_id,
                "action",
            )
            yield {"type": "token", "text": reply_text}
            yield {"type": "action", "action": result}

            latency_ms = (time.perf_counter() - start) * 1000.0
            outcome = "action_ok" if result.get("ok") else "action_failed"
            error_msg = None if result.get("ok") else str(result.get("reason", "unknown error"))
            await asyncio.to_thread(
                self.db.log_request,
                request_id,
                session_id,
                seq,
                "action",
                "action",
                latency_ms,
                outcome,
                error_msg,
            )
            yield {
                "type": "done",
                "message_id": assistant_msg_id,
                "model": "action",
                "latency_ms": latency_ms,
            }
            return

        system_prompt_for_this_turn = self.system_prompt
        if self.memory_store is not None:
            try:
                if sensitive:
                    logger.info(
                        "Skipped fact extraction for sensitive input in session=%s",
                        session_id,
                    )
                    yield {"type": "memory", "status": "rejected", "key": None}
                else:
                    facts = await extract_facts(
                        cleaned_text,
                        self.rule_fact_extractor,
                        self.llm_fact_extractor if cloud_ok else None,
                    )
                    for fact in facts:
                        mem_res = await self.memory_store.upsert(fact, session_id, request_id)
                        status = mem_res["status"]
                        new_val = (
                            mem_res.get("new_value")
                            if "new_value" in mem_res
                            else (fact.value if status == "created" else None)
                        )
                        yield {
                            "type": "memory",
                            "status": status,
                            "key": fact.key,
                            "old_value": mem_res.get("old_value"),
                            "new_value": new_val,
                        }

                memories = await self.memory_store.retrieve(
                    cleaned_text,
                    k=self.memory_top_k,
                    min_score=self.memory_min_score,
                    margin=self.memory_margin,
                )
                if memories:
                    bullet_lines = "\n".join(
                        f"- {fact_to_sentence(m['key'], m['value'])}" for m in memories
                    )
                    system_prompt_for_this_turn = (
                        f"{self.system_prompt}\n\n"
                        "Facts the user told you earlier (use them when relevant; if the user "
                        f"corrects something, the newest statement wins):\n{bullet_lines}"
                    )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("Memory processing failed for session=%s: %s", session_id, exc)
                system_prompt_for_this_turn = self.system_prompt

        context = await self._build_context(session_id)

        decision: RouteDecision | None = None
        if self.router is not None:
            decision = self.router.decide(
                cleaned_text,
                sensitive=sensitive,
                simulate_cloud_outage=simulate_cloud_outage,
            )
            yield {
                "type": "route",
                "route": decision.route,
                "reason": decision.reason,
                "sensitive": decision.sensitive,
                "final": False,
            }
            initial_model = (
                self.router.local.name if decision.route == "local" else self.router.cloud.name
            )
            token_stream = self.router.stream(
                decision,
                context,
                system=system_prompt_for_this_turn,
            )
        else:
            initial_model = self.llm.name
            token_stream = self.llm.stream(context, system=system_prompt_for_this_turn)

        # Insert placeholder as interrupted before streaming; only promote to complete on finish.
        assistant_msg_id = await asyncio.to_thread(
            self.db.add_message,
            session_id,
            "assistant",
            "",
            "interrupted",
            request_id,
            initial_model,
        )

        chunks: list[str] = []
        stream_start = time.perf_counter()
        first_token_ms: float | None = None
        last_flush = stream_start
        needs_final_flush = True

        def _resolve_route_label() -> str:
            if decision is None:
                return "direct"
            final_r = decision.final_route or decision.route
            if decision.fallback_from == "cloud" and final_r == "local":
                return "local_fallback"
            if decision.fallback_from == "local" and final_r == "cloud":
                return "cloud_fallback"
            return final_r

        def _final_route_event() -> dict[str, Any]:
            assert decision is not None
            return {
                "type": "route",
                "route": decision.final_route or decision.route,
                "fallback_from": decision.fallback_from,
                "notice": decision.notice,
                "model": decision.model,
                "final": True,
            }

        try:
            async for chunk in token_stream:
                if first_token_ms is None:
                    first_token_ms = (time.perf_counter() - stream_start) * 1000.0
                chunks.append(chunk)
                yield {"type": "token", "text": chunk}

                now = time.perf_counter()
                if now - last_flush >= _FLUSH_INTERVAL_S:
                    await asyncio.to_thread(
                        self.db.update_message_content,
                        assistant_msg_id,
                        "".join(chunks),
                    )
                    last_flush = now
        except PrivacyBlockedError as exc:
            needs_final_flush = False
            notice_text = str(exc)
            await asyncio.to_thread(self.db.update_message_content, assistant_msg_id, notice_text)
            if decision is not None:
                yield _final_route_event()
            latency_ms = (time.perf_counter() - start) * 1000.0
            local_name = self.router.local.name if self.router is not None else initial_model
            await asyncio.to_thread(
                self.db.log_request,
                request_id,
                session_id,
                seq,
                "local",
                local_name,
                latency_ms,
                "privacy_blocked",
                notice_text,
                first_token_ms,
            )
            logger.warning(
                "Privacy blocked request_id=%s session=%s: %s",
                request_id,
                session_id,
                notice_text,
            )
            yield {"type": "error", "message": notice_text}
            return
        except LLMError as exc:
            partial = "".join(chunks)
            if partial:
                await asyncio.to_thread(
                    self.db.update_message_content,
                    assistant_msg_id,
                    partial,
                )
            needs_final_flush = False
            if decision is not None:
                yield _final_route_event()
            latency_ms = (time.perf_counter() - start) * 1000.0
            used_model = (decision.model if decision is not None else None) or initial_model
            await asyncio.to_thread(
                self.db.log_request,
                request_id,
                session_id,
                seq,
                _resolve_route_label(),
                used_model,
                latency_ms,
                "error",
                str(exc),
                first_token_ms,
            )
            logger.warning(
                "LLM error during request_id=%s session=%s model=%s: %s",
                request_id,
                session_id,
                used_model,
                exc,
            )
            yield {
                "type": "error",
                "message": "Sorry, I ran into a problem generating a response. Please try again.",
            }
            return
        finally:
            if needs_final_flush and chunks:
                self.db.update_message_content(assistant_msg_id, "".join(chunks))

        full_text = "".join(chunks)
        if _HALLUCINATED_ACTION_RE.search(full_text):
            logger.warning("hallucinated_action_claim_blocked")
            full_text = _SAFE_NO_ACTION_REPLY
        await asyncio.to_thread(self.db.update_message_content, assistant_msg_id, full_text)
        used_model = (decision.model if decision is not None else None) or initial_model
        if decision is not None and decision.model and decision.model != initial_model:
            await asyncio.to_thread(self.db.update_message_model, assistant_msg_id, decision.model)

        if decision is not None:
            yield _final_route_event()

        is_latest = await asyncio.to_thread(self.db.is_latest_seq, session_id, seq)
        if not is_latest:
            await asyncio.to_thread(self.db.update_message_status, assistant_msg_id, "discarded")
            needs_final_flush = False
            latency_ms = (time.perf_counter() - start) * 1000.0
            await asyncio.to_thread(
                self.db.log_request,
                request_id,
                session_id,
                seq,
                _resolve_route_label(),
                used_model,
                latency_ms,
                "stale",
                None,
                first_token_ms,
            )
            yield {"type": "stale"}
            return

        await asyncio.to_thread(self.db.update_message_status, assistant_msg_id, "complete")
        needs_final_flush = False

        latency_ms = (time.perf_counter() - start) * 1000.0
        await asyncio.to_thread(
            self.db.log_request,
            request_id,
            session_id,
            seq,
            _resolve_route_label(),
            used_model,
            latency_ms,
            "complete",
            None,
            first_token_ms,
        )
        logger.info(
            "Completed request_id=%s session=%s msg_id=%d route=%s model=%s latency_ms=%.1f",
            request_id,
            session_id,
            assistant_msg_id,
            _resolve_route_label(),
            used_model,
            latency_ms,
        )
        yield {
            "type": "done",
            "message_id": assistant_msg_id,
            "model": used_model,
            "latency_ms": latency_ms,
        }

    async def submit(self, session_id: str, text: str) -> list[dict[str, Any]]:
        """Run `handle_message` as an inflight task per session, cancelling any older running task."""
        prev_task = self._inflight.get(session_id)
        if prev_task is not None and not prev_task.done():
            prev_task.cancel()

        async def _collect() -> list[dict[str, Any]]:
            events: list[dict[str, Any]] = []
            async for event in self.handle_message(session_id, text):
                events.append(event)
            return events

        task = asyncio.create_task(_collect())
        self._inflight[session_id] = task
        try:
            return await task
        except asyncio.CancelledError:
            return [{"type": "cancelled"}]
        finally:
            if self._inflight.get(session_id) is task:
                self._inflight.pop(session_id, None)
