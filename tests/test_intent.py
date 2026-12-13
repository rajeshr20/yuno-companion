"""Unit tests for companion.intent (RuleIntentParser, LLMIntentParser, parse_intent)."""

from __future__ import annotations

import pytest

from companion.intent import Intent, LLMIntentParser, RuleIntentParser, parse_intent
from companion.llm_clients import FakeLLM


ACTIVE = [
    {"id": 10, "status": "PENDING", "payload": {"task": "call Rahul", "time": "18:00"}},
]


@pytest.mark.parametrize(
    ("text", "expected_task", "expected_time"),
    [
        ("remind me to call Rahul at 6 PM", "call Rahul", "18:00"),
        ("set a reminder to take meds at 6:30 pm", "take meds", "18:30"),
        ("remind me to check oven at 18:00", "check oven", "18:00"),
        ("remind me to stretch at 7", "stretch", "19:00"),
        ("remind me to wake up at 6am", "wake up", "06:00"),
        ("remind me to eat lunch at 12pm", "eat lunch", "12:00"),
        ("remind me to sleep at 12 am", "sleep", "00:00"),
    ],
)
def test_rule_parser_create_and_time_formats(
    text: str,
    expected_task: str,
    expected_time: str,
) -> None:
    parser = RuleIntentParser()
    intent = parser.parse(text, [])
    assert intent is not None
    assert intent.kind == "create_reminder"
    assert intent.task == expected_task
    assert intent.time == expected_time


@pytest.mark.parametrize(
    ("text", "expected_time"),
    [
        ("make that 7pm", "19:00"),
        ("change it to 8:30 pm", "20:30"),
        ("actually 9", "21:00"),
        ("actually, make it 19:30", "19:30"),
        ("move it to 6:15 pm", "18:15"),
        ("Actually, make that 7 PM", "19:00"),
        ("Actually make that 7pm", "19:00"),
        ("actually, make that 7pm", "19:00"),
        ("No wait, make it 7", "19:00"),
        ("Sorry, change it to 7:30 pm", "19:30"),
        ("Hey, move it to 8", "20:00"),
        ("Please make that 6:45 pm", "18:45"),
    ],
)
def test_rule_parser_modify_reminder(text: str, expected_time: str) -> None:
    parser = RuleIntentParser()
    intent = parser.parse(text, ACTIVE)
    assert intent is not None
    assert intent.kind == "modify_reminder"
    assert intent.time == expected_time
    assert intent.target_action_id == 10


@pytest.mark.parametrize(
    "text",
    [
        "cancel the reminder",
        "cancel that",
        "never mind the reminder",
    ],
)
def test_rule_parser_cancel_reminder(text: str) -> None:
    parser = RuleIntentParser()
    intent = parser.parse(text, ACTIVE)
    assert intent is not None
    assert intent.kind == "cancel_reminder"
    assert intent.target_action_id == 10


def test_rule_parser_modify_or_cancel_without_active_returns_chat() -> None:
    parser = RuleIntentParser()
    assert parser.parse("make that 7pm", []) == Intent(kind="chat", confidence=0.8)
    assert parser.parse("cancel that", []) == Intent(kind="chat", confidence=0.8)
    assert parser.parse("7", []) == Intent(kind="chat", confidence=0.8)


@pytest.mark.parametrize(
    "text",
    [
        "How is the weather today?",
        "Actually I prefer green tea.",
        "No, I don't like coffee",
        "Wait, what is 2+2?",
        "Tell me a joke about Python.",
    ],
)
def test_rule_parser_chat_messages(text: str) -> None:
    parser = RuleIntentParser()
    intent = parser.parse(text, ACTIVE)
    assert intent is not None
    assert intent.kind == "chat"


@pytest.mark.parametrize(
    "text",
    [
        "remind me to call Rahul tomorrow evening",
        "set a reminder for my dentist appointment",
        "change it to later tonight",
        "can you reschedule that for after dinner?",
    ],
)
def test_rule_parser_ambiguous_action_like_text_returns_none(text: str) -> None:
    parser = RuleIntentParser()
    assert parser.parse(text, ACTIVE) is None


async def test_parse_intent_falls_back_to_llm_on_ambiguous_text() -> None:
    rule_parser = RuleIntentParser()
    fake_llm = FakeLLM(
        chunks=[
            '{"kind": "modify_reminder", "task": null, "time": "20:00", '
            '"target_action_id": 10, "confidence": 0.88}'
        ]
    )
    llm_parser = LLMIntentParser(fake_llm)

    intent = await parse_intent(
        "can you push it to after dinner around 8",
        ACTIVE,
        rule_parser,
        llm_parser,
    )
    assert intent.kind == "modify_reminder"
    assert intent.time == "20:00"
    assert intent.target_action_id == 10


async def test_llm_intent_parser_invalid_json_falls_back_to_chat() -> None:
    fake_llm = FakeLLM(chunks=["not valid json at all"])
    llm_parser = LLMIntentParser(fake_llm)
    intent = await llm_parser.parse("remind me soon", ACTIVE)
    assert intent.kind == "chat"
    assert intent.confidence == 0.0


def test_actually_green_tea_with_active_reminders_returns_chat() -> None:
    parser = RuleIntentParser()
    intent = parser.parse("Actually I prefer green tea.", ACTIVE)
    assert intent is not None
    assert intent.kind == "chat"


def test_fuzzy_reminder_typo_with_time_returns_none_and_math_stays_chat() -> None:
    parser = RuleIntentParser()
    assert parser.parse("set rahul remainder at n7pm", []) is None

    math_intent = parser.parse("What is the remainder of 17 divided by 5?", [])
    assert math_intent is not None
    assert math_intent.kind == "chat"

    exact_intent = parser.parse("remind me to call Rahul at 6 PM", [])
    assert exact_intent is not None
    assert exact_intent.kind == "create_reminder"
    assert exact_intent.task == "call Rahul"
    assert exact_intent.time == "18:00"


async def test_parse_intent_fuzzy_typo_falls_back_to_llm_create_reminder() -> None:
    rule_parser = RuleIntentParser()
    fake_llm = FakeLLM(
        chunks=[
            '{"kind": "create_reminder", "task": "call Rahul", "time": "19:00", '
            '"target_action_id": null, "confidence": 0.9}'
        ]
    )
    llm_parser = LLMIntentParser(fake_llm)

    intent = await parse_intent(
        "set rahul remainder at n7pm",
        [],
        rule_parser,
        llm_parser,
    )
    assert intent.kind == "create_reminder"
    assert intent.task == "call Rahul"
    assert intent.time == "19:00"


def test_fuzzy_reminder_without_task_modifies_active_or_clarifies() -> None:
    parser = RuleIntentParser()

    mod_intent = parser.parse("make the remainder at 6", ACTIVE)
    assert mod_intent is not None
    assert mod_intent.kind == "modify_reminder"
    assert mod_intent.time == "18:00"
    assert mod_intent.target_action_id == 10

    clarify_intent = parser.parse("make the remainder at 6", [])
    assert clarify_intent is not None
    assert clarify_intent.kind == "clarify"
    assert clarify_intent.clarification == "What should I remind you about?"


def test_reschedule_with_and_without_active_reminder() -> None:
    parser = RuleIntentParser()

    mod_intent = parser.parse("change the time into 4pm", ACTIVE)
    assert mod_intent is not None
    assert mod_intent.kind == "modify_reminder"
    assert mod_intent.time == "16:00"
    assert mod_intent.target_action_id == 10

    no_active = parser.parse("change the time into 4pm", [])
    assert no_active is not None
    assert no_active.kind == "clarify"
    assert no_active.clarification == (
        "You don't have an active reminder to change. "
        "Say 'Remind me to <task> at <time>' to set one."
    )
