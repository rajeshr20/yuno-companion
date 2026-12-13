"""Intent parsing for chat vs. reminder actions using deterministic rules with LLM fallback."""

from __future__ import annotations

import asyncio
import difflib
import json
import logging
import re
from typing import Any, Literal

from pydantic import BaseModel, ValidationError

from companion.llm_clients import LLMClient

logger = logging.getLogger(__name__)

_TIME_RE = re.compile(r"^\s*(\d{1,2})(?::(\d{2}))?\s*(am|pm)?\s*$", re.IGNORECASE)
_CREATE_RE = re.compile(
    r"^(?:remind\s+me\s+to|set\s+(?:a\s+)?reminder\s+to)\s+(.+?)\s+at\s+(.+?)[.!?]*$",
    re.IGNORECASE,
)
_FILLER_PREFIX_RE = re.compile(
    r"^(?:no\s+wait|could\s+you|can\s+you|i\s+meant|i\s+mean|"
    r"actually|please|sorry|okay|wait|hmm|hey|ok|no|um|oh)"
    r"(?:,\s*|\s+)",
    re.IGNORECASE,
)
_BARE_TIME_RE = re.compile(r"^(\d{1,2}(?::\d{2})?(?:\s*(?:am|pm))?)[.!?]*$", re.IGNORECASE)
_MODIFY_RE = re.compile(
    r"^(?:make\s+that|change\s+(?:it|that|the\s+time)\s+(?:to|into)|make\s+it|"
    r"move\s+(?:it|that|the\s+time)\s+to|reschedule\s+(?:it|that|the\s+time)\s+to)\s+(.+?)[.!?]*$",
    re.IGNORECASE,
)
_NO_ACTIVE_CHANGE_VERB_RE = re.compile(
    r"\b(?:reschedule|change|cancel|delete)\b",
    re.IGNORECASE,
)
_NO_ACTIVE_TARGET_HINT_RE = re.compile(
    r"(?:\b(?:reminder|alarm|the\s+time)\b|\b\d{1,2}(?::\d{2})?\s*(?:am|pm)\b|"
    r"\b\d{1,2}:\d{2}\b|\b(?:at|to|into|for)\s+\d{1,2}\b)",
    re.IGNORECASE,
)
_NO_ACTIVE_REMINDER_MSG = (
    "You don't have an active reminder to change. "
    "Say 'Remind me to <task> at <time>' to set one."
)
_CANCEL_RE = re.compile(
    r"^(?:cancel\s+(?:the\s+)?reminder|cancel\s+that|never\s*mind\s+(?:the\s+reminder|that)|"
    r"delete\s+(?:the\s+)?reminder)[.!?]*$",
    re.IGNORECASE,
)
_REMINDER_HINT_RE = re.compile(
    r"\b(?:remind(?:er)?|reschedule|make\s+that|move\s+it\s+to|change\s+it\s+to|cancel\s+that)\b",
    re.IGNORECASE,
)
_ACTIVE_AMBIGUOUS_RE = re.compile(
    r"(?:\b\d{1,2}:\d{2}(?:\s*(?:am|pm))?\b|"
    r"\b\d{1,2}\s*(?:am|pm)\b|"
    r"\b(?:at|around|by|to|for|till|until)\s+\d{1,2}(?::\d{2})?\b|"
    r"\b(?:push|move|shift|reschedule|postpone|delay|later|earlier|change|make\s+it|make\s+that)\b)",
    re.IGNORECASE,
)
_FUZZY_REMINDER_TARGETS = ("remind", "reminder", "reminders", "alarm")
_TIME_EXPR_HINT_RE = re.compile(
    r"(?:\b[a-z]?\d{1,2}(?::\d{2})?\s*(?:am|pm)\b|\b\d{1,2}:\d{2}\b)",
    re.IGNORECASE,
)
_TIME_WITH_PREP_RE = re.compile(
    r"(?:\b(?:at|to|for|around|by)\s+)?(\d{1,2}(?::\d{2})?\s*(?:am|pm))\b|"
    r"\b(?:at|to|for|around|by)\s+(\d{1,2}(?::\d{2})?)\b",
    re.IGNORECASE,
)
_GENERIC_REMINDER_FILLER = frozenset(
    {
        "make",
        "set",
        "change",
        "move",
        "put",
        "create",
        "add",
        "the",
        "a",
        "an",
        "my",
        "that",
        "it",
        "this",
        "for",
        "at",
        "to",
        "on",
        "me",
        "please",
    }
)


def _is_fuzzy_reminder_token(token: str) -> bool:
    """Return True if `token` is a reminder keyword or close typo (ratio >= 0.75)."""
    return len(token) >= 4 and bool(
        difflib.get_close_matches(token, _FUZZY_REMINDER_TARGETS, n=1, cutoff=0.75)
    )


def _has_fuzzy_reminder_word(text: str) -> bool:
    """Return True if any token is a reminder keyword or close typo (ratio >= 0.75)."""
    return any(_is_fuzzy_reminder_token(tok) for tok in re.findall(r"[a-z]+", text.lower()))


def has_reminder_keyword(text: str) -> bool:
    """Return True if `text` contains any explicit or fuzzy reminder/alarm keyword."""
    return bool(_REMINDER_HINT_RE.search(text) or _has_fuzzy_reminder_word(text))


class Intent(BaseModel):
    """Structured intent extracted from a user message."""

    kind: Literal["chat", "create_reminder", "modify_reminder", "cancel_reminder", "clarify"]
    task: str | None = None
    time: str | None = None
    target_action_id: int | None = None
    clarification: str | None = None
    confidence: float = 1.0


def _normalize_time(raw_time: str) -> str | None:
    """Normalize time expressions (e.g. '6 PM', '6:30 pm', '18:00', '7') to 24h 'HH:MM'.

    Assumption: a bare hour 1-11 without an am/pm suffix (e.g. '7') is treated as PM ('19:00').
    """
    match = _TIME_RE.match(raw_time)
    if not match:
        return None

    hour = int(match.group(1))
    minute = int(match.group(2)) if match.group(2) is not None else 0
    meridiem = match.group(3).lower() if match.group(3) is not None else None

    if not (0 <= minute <= 59):
        return None

    if meridiem is not None:
        if not (1 <= hour <= 12):
            return None
        if meridiem == "am":
            hour = hour % 12
        else:
            hour = (hour % 12) + 12
    else:
        if not (0 <= hour <= 23):
            return None
        if 1 <= hour <= 11:
            hour += 12

    return f"{hour:02d}:{minute:02d}"


def _latest_active_reminder_id(active_reminders: list[dict[str, Any]]) -> int | None:
    """Return the ID of the most recent PENDING or EXECUTED reminder, or None."""
    eligible = [
        r for r in active_reminders if r.get("status") in ("PENDING", "EXECUTED") and "id" in r
    ]
    if not eligible:
        return None
    latest = max(eligible, key=lambda r: int(r["id"]))
    return int(latest["id"])


def _normalize_text(text: str) -> str:
    """Trim and repeatedly strip leading filler words/phrases while keeping a non-empty remainder."""
    cleaned = text.strip()
    while cleaned:
        match = _FILLER_PREFIX_RE.match(cleaned)
        if not match:
            break
        remainder = cleaned[match.end():].strip()
        if not remainder:
            break
        cleaned = remainder
    return cleaned


class RuleIntentParser:
    """Deterministic regex-based parser for reminder create/modify/cancel and chat."""

    def parse(self, text: str, active_reminders: list[dict[str, Any]]) -> Intent | None:
        """Parse `text` into an Intent, or return None if reminder-like but ambiguous."""
        if not isinstance(text, str) or not text.strip():
            return Intent(kind="chat", confidence=1.0)

        cleaned = _normalize_text(text)

        if _CANCEL_RE.match(cleaned):
            target_id = _latest_active_reminder_id(active_reminders)
            if target_id is None:
                if _NO_ACTIVE_CHANGE_VERB_RE.search(cleaned) and _NO_ACTIVE_TARGET_HINT_RE.search(cleaned):
                    return Intent(
                        kind="clarify",
                        clarification=_NO_ACTIVE_REMINDER_MSG,
                        confidence=0.9,
                    )
                return Intent(kind="chat", confidence=0.8)
            return Intent(
                kind="cancel_reminder",
                target_action_id=target_id,
                confidence=0.95,
            )

        modify_match = _MODIFY_RE.match(cleaned)
        if modify_match:
            norm_time = _normalize_time(modify_match.group(1))
            if norm_time is None:
                return None
            target_id = _latest_active_reminder_id(active_reminders)
            if target_id is None:
                if _NO_ACTIVE_CHANGE_VERB_RE.search(cleaned) and _NO_ACTIVE_TARGET_HINT_RE.search(cleaned):
                    return Intent(
                        kind="clarify",
                        clarification=_NO_ACTIVE_REMINDER_MSG,
                        confidence=0.9,
                    )
                return Intent(kind="chat", confidence=0.8)
            return Intent(
                kind="modify_reminder",
                time=norm_time,
                target_action_id=target_id,
                confidence=0.95,
            )

        bare_time_match = _BARE_TIME_RE.match(cleaned)
        if bare_time_match:
            norm_time = _normalize_time(bare_time_match.group(1))
            if norm_time is not None:
                target_id = _latest_active_reminder_id(active_reminders)
                if target_id is None:
                    return Intent(kind="chat", confidence=0.8)
                return Intent(
                    kind="modify_reminder",
                    time=norm_time,
                    target_action_id=target_id,
                    confidence=0.9,
                )

        create_match = _CREATE_RE.match(cleaned)
        if create_match:
            task = create_match.group(1).strip()
            norm_time = _normalize_time(create_match.group(2))
            if task and norm_time is not None:
                return Intent(
                    kind="create_reminder",
                    task=task,
                    time=norm_time,
                    confidence=0.95,
                )
            return None

        if _has_fuzzy_reminder_word(cleaned):
            time_match = _TIME_WITH_PREP_RE.search(cleaned)
            if time_match:
                raw_time = time_match.group(1) or time_match.group(2)
                norm_time = _normalize_time(raw_time) if raw_time else None
                if norm_time is not None:
                    without_time = (
                        cleaned[: time_match.start()] + " " + cleaned[time_match.end() :]
                    )
                    leftover_tokens = [
                        tok
                        for tok in re.findall(r"[a-z0-9]+", without_time.lower())
                        if tok not in _GENERIC_REMINDER_FILLER and not _is_fuzzy_reminder_token(tok)
                    ]
                    if not leftover_tokens:
                        target_id = _latest_active_reminder_id(active_reminders)
                        if target_id is not None:
                            return Intent(
                                kind="modify_reminder",
                                time=norm_time,
                                target_action_id=target_id,
                                confidence=0.85,
                            )
                        return Intent(
                            kind="clarify",
                            time=norm_time,
                            clarification="What should I remind you about?",
                            confidence=0.9,
                        )

        if not active_reminders and _NO_ACTIVE_CHANGE_VERB_RE.search(cleaned) and _NO_ACTIVE_TARGET_HINT_RE.search(cleaned):
            return Intent(
                kind="clarify",
                clarification=_NO_ACTIVE_REMINDER_MSG,
                confidence=0.9,
            )

        if _REMINDER_HINT_RE.search(cleaned):
            return None

        if _has_fuzzy_reminder_word(cleaned) and _TIME_EXPR_HINT_RE.search(cleaned):
            return None

        if active_reminders and _ACTIVE_AMBIGUOUS_RE.search(cleaned):
            return None

        return Intent(kind="chat", confidence=0.9)


class LLMIntentParser:
    """LLM-backed fallback intent parser returning validated Pydantic Intent objects."""

    def __init__(self, llm: LLMClient) -> None:
        """Initialize the LLM intent parser with an async LLMClient."""
        self.llm = llm

    async def parse(self, text: str, active_reminders: list[dict[str, Any]]) -> Intent:
        """Ask the LLM to classify `text` as strict JSON matching `Intent`."""
        system = (
            "You are an intent classifier. Return ONLY a JSON object (no markdown, no prose) "
            "matching this schema:\n"
            '{"kind": "chat"|"create_reminder"|"modify_reminder"|"cancel_reminder", '
            '"task": string|null, "time": "HH:MM"|null, '
            '"target_action_id": integer|null, "confidence": float}\n'
            f"Active reminders: {json.dumps(active_reminders)}"
        )
        try:
            raw = await self.llm.generate([{"role": "user", "content": text}], system=system)
            cleaned = raw.strip()
            if cleaned.startswith("```"):
                cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE).strip()
            data = json.loads(cleaned)
            return Intent.model_validate(data)
        except asyncio.CancelledError:
            raise
        except (Exception, ValidationError) as exc:
            logger.warning("LLMIntentParser failed, falling back to chat: %s", exc)
            return Intent(kind="chat", confidence=0.0)


async def parse_intent(
    text: str,
    active_reminders: list[dict[str, Any]],
    rule_parser: RuleIntentParser,
    llm_parser: LLMIntentParser | None = None,
) -> Intent:
    """Parse intent using deterministic rules first, falling back to `llm_parser` when ambiguous."""
    rule_result = rule_parser.parse(text, active_reminders)
    if rule_result is not None:
        logger.debug("parse_intent path=rules kind=%s", rule_result.kind)
        return rule_result
    if llm_parser is not None:
        llm_result = await llm_parser.parse(text, active_reminders)
        path = (
            "llm_failed_fallback_chat"
            if llm_result.kind == "chat" and llm_result.confidence == 0.0
            else "llm"
        )
        logger.debug("parse_intent path=%s kind=%s", path, llm_result.kind)
        return llm_result
    logger.debug("parse_intent path=llm_failed_fallback_chat kind=chat")
    return Intent(kind="chat", confidence=0.0)
