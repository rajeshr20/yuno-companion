"""Unit and integration tests for Gemini quota exhaustion handling and benchmark stop."""

from __future__ import annotations

from pathlib import Path

from companion.action_manager import ActionManager
from companion.agent_manager import AgentManager
from companion.database import Database
from companion.intent import Intent, RuleIntentParser
from companion.llm_clients import (
    FakeLLM,
    LLMQuotaExhaustedError,
    LLMTransientError,
    classify_gemini_error,
    stream_with_retry,
)
from companion.memory import FakeEmbedder, MemoryStore, RuleFactExtractor
from companion.model_router import CLOUD_QUOTA_NOTICE, ModelRouter, RouterState
from scripts.benchmark_routes import run_benchmark


class _FakeClock:
    def __init__(self, now: float = 1000.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


async def _collect(router: ModelRouter, decision, prompt: str) -> str:
    parts: list[str] = []
    async for chunk in router.stream(decision, [{"role": "user", "content": prompt}]):
        parts.append(chunk)
    return "".join(parts)


def test_classify_gemini_429_daily_quota_returns_quota_exhausted() -> None:
    details = {
        "error": {
            "code": 429,
            "status": "RESOURCE_EXHAUSTED",
            "details": [
                {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "9994s"},
                {
                    "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                    "violations": [{"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}],
                },
            ],
        }
    }
    err = classify_gemini_error(
        429,
        "Generate content requests per day limit exceeded on Free Tier",
        details,
    )
    assert isinstance(err, LLMQuotaExhaustedError)
    assert err.retry_after_s == 9994.0


def test_classify_gemini_429_short_per_minute_stays_transient() -> None:
    details = [
        {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "5s"},
        {
            "@type": "type.googleapis.com/google.rpc.QuotaFailure",
            "violations": [{"quotaId": "GenerateRequestsPerMinutePerProjectPerModel-FreeTier"}],
        },
    ]
    err = classify_gemini_error(429, "Rate limit exceeded", details)
    assert isinstance(err, LLMTransientError)


def test_classify_gemini_429_malformed_details_does_not_raise() -> None:
    err_none = classify_gemini_error(429, "Too many requests", None)
    assert isinstance(err_none, LLMTransientError)

    err_odd = classify_gemini_error(429, "Too many requests", {"unexpected": [123, "bad"]})
    assert isinstance(err_odd, LLMTransientError)

    long_body = "x" * 400
    err_daily_msg = classify_gemini_error(429, f"requests per day limit: {long_body}", "not-a-dict")
    assert isinstance(err_daily_msg, LLMQuotaExhaustedError)
    assert len(str(err_daily_msg)) < 250


async def test_stream_with_retry_does_not_retry_quota_exhausted() -> None:
    calls = 0

    async def failing_stream():
        nonlocal calls
        calls += 1
        raise LLMQuotaExhaustedError("quota exhausted", retry_after_s=9994.0)
        yield "never"  # pragma: no cover

    try:
        async for _ in stream_with_retry(failing_stream, max_retries=2, base_delay=0.001):
            pass
    except LLMQuotaExhaustedError:
        pass
    assert calls == 1


async def test_router_quota_exhausted_caps_trip_at_one_hour_and_recovers() -> None:
    clock = _FakeClock()
    state = RouterState(failure_threshold=3, cooldown_s=30.0, clock=clock)
    local = FakeLLM(chunks=["Local quota fallback."], name="local-qwen")

    class _QuotaThenOkCloud(FakeLLM):
        async def stream(self, messages, system=None):
            self.calls += 1
            if self.calls == 1:
                raise LLMQuotaExhaustedError("daily quota", retry_after_s=9994.0)
            yield "Cloud recovered!"

    cloud = _QuotaThenOkCloud(chunks=["unused"], name="cloud-gemini")
    router = ModelRouter(local=local, cloud=cloud, state=state)

    # 1st request hits quota -> falls back to local with quota notice, trips breaker for 3600s.
    d1 = router.decide("Explain black holes")
    out1 = await _collect(router, d1, "Explain black holes")
    assert out1 == "Local quota fallback."
    assert d1.final_route == "local"
    assert d1.notice == CLOUD_QUOTA_NOTICE
    assert state.cloud_breaker.state == "open"
    assert state.cloud_quota_reset_at is not None

    # Still open at 3599s -> next request does NOT call cloud.
    clock.advance(3599.0)
    assert router.cloud_available() is False
    d2 = router.decide("Explain black holes")
    assert d2.route == "local"
    assert "cloud quota exhausted until" in d2.reason
    await _collect(router, d2, "Explain black holes")
    assert cloud.calls == 1

    # Past 3600s cap -> half-open trial reaches cloud and succeeds, closing the breaker.
    clock.advance(2.0)
    assert router.cloud_available() is True
    assert state.cloud_breaker.state == "half_open"
    d3 = router.decide("Explain black holes")
    assert d3.route == "cloud"
    out3 = await _collect(router, d3, "Explain black holes")
    assert out3 == "Cloud recovered!"
    assert state.cloud_breaker.state == "closed"


async def test_sensitive_message_with_quota_exhausted_never_calls_cloud() -> None:
    clock = _FakeClock()
    state = RouterState(clock=clock)
    state.cloud_breaker.trip(3600.0)
    state.set_cloud_quota_reset(3600.0)
    local = FakeLLM(chunks=["Safe local reply."], name="local-qwen")
    cloud = FakeLLM(chunks=["Cloud"], name="cloud-gemini")
    router = ModelRouter(local=local, cloud=cloud, state=state)

    d = router.decide("my password is hunter2 and explain RSA", sensitive=True)
    assert d.route == "local"
    out = await _collect(router, d, "my password is hunter2 and explain RSA")
    assert out == "Safe local reply."
    assert cloud.calls == 0


async def test_agent_skips_llm_parsers_when_cloud_unavailable(tmp_path: Path) -> None:
    class _RecIntent:
        def __init__(self) -> None:
            self.calls = 0

        async def parse(self, text: str, active_reminders: list) -> Intent:
            self.calls += 1
            return Intent(kind="chat", confidence=1.0)

    class _RecFacts:
        def __init__(self) -> None:
            self.calls = 0

        async def extract(self, text: str) -> list:
            self.calls += 1
            return []

    clock = _FakeClock()
    state = RouterState(clock=clock)
    state.cloud_breaker.trip(3600.0)
    state.set_cloud_quota_reset(3600.0)

    local = FakeLLM(chunks=["Local answer."], name="local-qwen")
    cloud = FakeLLM(chunks=["Cloud"], name="cloud-gemini")
    router = ModelRouter(local=local, cloud=cloud, state=state)
    rec_intent = _RecIntent()
    rec_facts = _RecFacts()
    db = Database(tmp_path / "companion.db")

    agent = AgentManager(
        db=db,
        llm=cloud,
        action_manager=ActionManager(db=db, execution_delay_s=0.5),
        rule_parser=RuleIntentParser(),
        llm_parser=rec_intent,  # type: ignore[arg-type]
        memory_store=MemoryStore(db=db, embedder=FakeEmbedder()),
        rule_fact_extractor=RuleFactExtractor(),
        llm_fact_extractor=rec_facts,  # type: ignore[arg-type]
        router=router,
    )

    events = [e async for e in agent.handle_message("s1", "I prefer quiet mornings and maybe remind me")]
    assert events[-1]["type"] == "done"
    assert rec_intent.calls == 0
    assert rec_facts.calls == 0
    assert cloud.calls == 0


async def test_benchmark_stops_immediately_on_quota_exhausted() -> None:
    class _QuotaCloud(FakeLLM):
        async def stream(self, messages, system=None):
            self.calls += 1
            raise LLMQuotaExhaustedError("daily limit exceeded", retry_after_s=9994.0)
            yield "never"  # pragma: no cover

    cloud = _QuotaCloud(chunks=["unused"], name="cloud-stub", max_retries=0)
    payload = await run_benchmark(
        local_client=None,
        cloud_client=cloud,
        prompts=["p1", "p2", "p3"],
        runs_per_prompt=3,
    )
    assert cloud.calls == 1
    assert len(payload["runs"]) == 1
    assert payload["runs"][0]["ok"] is False
    assert payload["cloud_skipped"] is not None
    assert payload["cloud_skipped"]["skipped_runs"] == 8
