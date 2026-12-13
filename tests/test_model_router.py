"""Unit, concurrency, and invariant tests for companion.model_router."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import pytest

from companion import llm_clients
from companion.llm_clients import FakeLLM, LLMPermanentError, LLMTransientError, stream_with_retry
from companion.model_router import (
    CLOUD_FALLBACK_NOTICE,
    CircuitBreaker,
    ModelRouter,
    RouterState,
)


class _FakeClock:
    """Controllable monotonic clock for deterministic CircuitBreaker tests."""

    def __init__(self, now: float = 100.0) -> None:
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


def test_decide_routing_basics() -> None:
    local = FakeLLM(chunks=["hi"], name="local")
    cloud = FakeLLM(chunks=["ok"], name="cloud")
    router = ModelRouter(local=local, cloud=cloud, state=RouterState())

    assert router.decide("hi").route == "local"
    assert router.decide("thanks!").route == "local"
    assert (
        router.decide("Explain the difference between TCP and UDP with examples").route == "cloud"
    )
    assert router.decide("What is the capital of France?").route == "cloud"


async def test_sensitive_complex_routes_local_without_calling_cloud() -> None:
    local = FakeLLM(chunks=["local-reply"], name="local")
    cloud = FakeLLM(chunks=["cloud-reply"], name="cloud")
    router = ModelRouter(local=local, cloud=cloud, state=RouterState())

    decision = router.decide(
        "Explain why my password is secret and compare it",
        sensitive=True,
    )
    assert decision.route == "local"
    out = await _collect(router, decision, "Explain why my password is secret and compare it")
    assert out == "local-reply"
    assert cloud.calls == 0
    assert local.calls == 1


async def test_sensitive_local_unavailable_raises_and_never_calls_cloud() -> None:
    local = FakeLLM(chunks=["unused"], name="local", available=False)
    cloud = FakeLLM(chunks=["cloud-reply"], name="cloud")
    router = ModelRouter(local=local, cloud=cloud, state=RouterState())

    decision = router.decide("my password is hunter2", sensitive=True)
    with pytest.raises(LLMPermanentError):
        await _collect(router, decision, "my password is hunter2")
    assert cloud.calls == 0


async def test_cloud_transient_failure_before_first_chunk_falls_back_to_local() -> None:
    local = FakeLLM(chunks=["from-local"], name="local")
    cloud = FakeLLM(chunks=["unused"], fail_times=5, fail_with=LLMTransientError, name="cloud")
    router = ModelRouter(local=local, cloud=cloud, state=RouterState())

    decision = router.decide("Explain TCP vs UDP")
    out = await _collect(router, decision, "Explain TCP vs UDP")

    assert out == "from-local"
    assert decision.final_route == "local"
    assert decision.fallback_from == "cloud"
    assert decision.notice == CLOUD_FALLBACK_NOTICE


async def test_cloud_failure_after_first_chunk_propagates_without_fallback() -> None:
    local = FakeLLM(chunks=["from-local"], name="local")
    cloud = FakeLLM(
        chunks=["first ", "second"],
        fail_times=1,
        fail_after_chunks=1,
        fail_with=LLMTransientError,
        name="cloud",
    )
    router = ModelRouter(local=local, cloud=cloud, state=RouterState())

    decision = router.decide("Explain TCP vs UDP")
    with pytest.raises(LLMTransientError):
        await _collect(router, decision, "Explain TCP vs UDP")
    assert local.calls == 0


async def test_local_unavailable_smalltalk_falls_back_to_cloud() -> None:
    local = FakeLLM(chunks=["unused"], name="local", available=False)
    cloud = FakeLLM(chunks=["from-cloud"], name="cloud")
    router = ModelRouter(local=local, cloud=cloud, state=RouterState())

    decision = router.decide("hi")
    out = await _collect(router, decision, "hi")
    assert out == "from-cloud"
    assert decision.fallback_from == "local"
    assert decision.final_route == "cloud"


async def test_both_unavailable_raises() -> None:
    local = FakeLLM(chunks=["unused"], name="local", available=False)
    cloud = FakeLLM(chunks=["unused"], fail_times=5, fail_with=LLMTransientError, name="cloud")
    router = ModelRouter(local=local, cloud=cloud, state=RouterState())

    decision = router.decide("hi")
    with pytest.raises(LLMTransientError):
        await _collect(router, decision, "hi")


@pytest.fixture
def fast_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    """Override stream_with_retry base_delay to 0.001s while forwarding all arguments."""
    orig_retry = stream_with_retry

    def fast_retry(make_stream, **kwargs):
        kwargs["base_delay"] = 0.001
        return orig_retry(make_stream, **kwargs)

    monkeypatch.setattr(llm_clients, "stream_with_retry", fast_retry)


async def test_breaker_opens_then_failed_trial_reopens(fast_retries: None) -> None:
    clock = _FakeClock()
    failure_threshold = 3
    state = RouterState(failure_threshold=failure_threshold, cooldown_s=30.0, clock=clock)
    local = FakeLLM(chunks=["local-ok"], name="local")
    # Very large fail_times so retries never exhaust failures during the trial request.
    cloud = FakeLLM(chunks=["cloud-ok"], fail_times=1000, fail_with=LLMTransientError, name="cloud")
    router = ModelRouter(local=local, cloud=cloud, state=state)

    for _ in range(failure_threshold):
        d = router.decide("Explain gravity")
        assert d.route == "cloud"
        await _collect(router, d, "Explain gravity")

    assert state.cloud_breaker.state == "open"
    calls_before_open_route = cloud.calls

    # 4th request routes straight to local without calling cloud.
    d4 = router.decide("Explain gravity")
    assert d4.route == "local"
    assert d4.fallback_from == "cloud"
    out4 = await _collect(router, d4, "Explain gravity")
    assert out4 == "local-ok"
    assert cloud.calls == calls_before_open_route

    # Advance past cooldown -> half_open trial goes to cloud, fails, and re-opens breaker.
    clock.advance(31.0)
    assert state.cloud_breaker.state == "half_open"
    d5 = router.decide("Explain gravity")
    assert d5.route == "cloud"
    await _collect(router, d5, "Explain gravity")
    assert state.cloud_breaker.state == "open"

    # Immediate follow-up routes to local without calling cloud.
    calls_after_failed_trial = cloud.calls
    d6 = router.decide("Explain gravity")
    assert d6.route == "local"
    assert d6.fallback_from == "cloud"
    assert await _collect(router, d6, "Explain gravity") == "local-ok"
    assert cloud.calls == calls_after_failed_trial


async def test_breaker_half_open_trial_success_closes(fast_retries: None) -> None:
    clock = _FakeClock()
    failure_threshold = 3
    state = RouterState(failure_threshold=failure_threshold, cooldown_s=30.0, clock=clock)
    local = FakeLLM(chunks=["local-ok"], name="local")
    cloud = FakeLLM(
        chunks=["cloud-ok"],
        fail_times=0,
        fail_with=LLMTransientError,
        name="cloud",
    )
    attempts_per_request = 1 + cloud.max_retries
    # Each failing request makes (1 + cloud.max_retries) attempts, so 3 requests = 3 * 3 = 9 calls.
    exact_fail_calls = failure_threshold * attempts_per_request
    cloud.fail_times = exact_fail_calls
    router = ModelRouter(local=local, cloud=cloud, state=state)

    for _ in range(failure_threshold):
        d = router.decide("Explain gravity")
        assert d.route == "cloud"
        await _collect(router, d, "Explain gravity")

    assert state.cloud_breaker.state == "open"
    assert cloud.calls == exact_fail_calls

    # After cooldown, the half-open trial reaches cloud and succeeds, closing the breaker.
    clock.advance(31.0)
    assert state.cloud_breaker.state == "half_open"
    d_trial = router.decide("Explain gravity")
    assert d_trial.route == "cloud"
    out = await _collect(router, d_trial, "Explain gravity")
    assert out == "cloud-ok"
    assert d_trial.final_route == "cloud"
    assert state.cloud_breaker.state == "closed"


async def test_permanent_cloud_error_opens_breaker_immediately() -> None:
    clock = _FakeClock()
    state = RouterState(failure_threshold=3, cooldown_s=30.0, clock=clock)
    local = FakeLLM(chunks=["local-ok"], name="local")
    cloud = FakeLLM(chunks=["unused"], fail_times=1, fail_with=LLMPermanentError, name="cloud")
    router = ModelRouter(local=local, cloud=cloud, state=state)

    d1 = router.decide("Explain gravity")
    await _collect(router, d1, "Explain gravity")
    assert state.cloud_breaker.state == "open"

    # Remains open at 5x cooldown because permanent errors open for 10x cooldown.
    clock.advance(150.0)
    assert state.cloud_breaker.state == "open"


async def test_simulate_cloud_outage_routes_local_without_calling_cloud() -> None:
    local = FakeLLM(chunks=["local-sim"], name="local")
    cloud = FakeLLM(chunks=["cloud-ok"], name="cloud")
    router = ModelRouter(local=local, cloud=cloud, state=RouterState())

    d = router.decide("Explain gravity", simulate_cloud_outage=True)
    assert d.route == "local"
    assert d.fallback_from == "cloud"
    out = await _collect(router, d, "Explain gravity")
    assert out == "local-sim"
    assert cloud.calls == 0


async def test_concurrent_requests_get_independent_route_decisions() -> None:
    local = FakeLLM(chunks=["local-fast"], delay_s=0.02, name="local")
    cloud = FakeLLM(chunks=["cloud-slow"], delay_s=0.03, name="cloud")
    router = ModelRouter(local=local, cloud=cloud, state=RouterState())

    d_local = router.decide("hi")
    d_cloud = router.decide("Explain TCP vs UDP")
    assert d_local is not d_cloud

    res_local, res_cloud = await asyncio.gather(
        _collect(router, d_local, "hi"),
        _collect(router, d_cloud, "Explain TCP vs UDP"),
    )
    assert res_local == "local-fast"
    assert res_cloud == "cloud-slow"
    assert d_local.final_route == "local"
    assert d_cloud.final_route == "cloud"


def test_circuit_breaker_half_open_allows_only_one_concurrent_trial() -> None:
    clock = _FakeClock()
    breaker = CircuitBreaker(failure_threshold=1, cooldown_s=10.0, clock=clock)
    breaker.record_failure()
    assert breaker.state == "open"

    clock.advance(11.0)
    with ThreadPoolExecutor(max_workers=10) as pool:
        results = list(pool.map(lambda _: breaker.allow(), range(10)))

    assert results.count(True) == 1
    assert results.count(False) == 9


async def test_sensitive_invariant_across_all_router_cases() -> None:
    cases_path = Path(__file__).resolve().parent / "data" / "router_cases.json"
    cases = json.loads(cases_path.read_text(encoding="utf-8"))
    local = FakeLLM(chunks=["safe-local"], name="local")
    cloud = FakeLLM(chunks=["cloud"], name="cloud")
    router = ModelRouter(local=local, cloud=cloud, state=RouterState())

    for item in cases:
        decision = router.decide(item["text"], sensitive=True)
        assert decision.route == "local"
        await _collect(router, decision, item["text"])
        assert decision.final_route == "local"

    assert cloud.calls == 0


def test_held_out_smalltalk_regression() -> None:
    local = FakeLLM(chunks=["ok"], name="local")
    cloud = FakeLLM(chunks=["ok"], name="cloud")
    router = ModelRouter(local=local, cloud=cloud, state=RouterState())

    assert router.decide("see you later").route == "local"
    assert router.decide("ok thanks").route == "local"
    assert router.decide("ok thanks now tell me about black holes").route == "cloud"


def test_trial_lease_expires_and_allows_new_trial() -> None:
    clock = _FakeClock()
    breaker = CircuitBreaker(
        failure_threshold=1,
        cooldown_s=10.0,
        clock=clock,
        trial_timeout_s=60.0,
    )
    breaker.record_failure()
    assert breaker.state == "open"

    clock.advance(11.0)
    assert breaker.allow() is True
    assert breaker.allow() is False

    clock.advance(60.0)
    assert breaker.allow() is True


async def test_cancelled_trial_releases_slot_immediately_without_clock_advance() -> None:
    clock = _FakeClock()
    state = RouterState(failure_threshold=1, cooldown_s=10.0, clock=clock, trial_timeout_s=60.0)
    local = FakeLLM(chunks=["local-ok"], name="local")
    cloud = FakeLLM(
        chunks=["cloud-ok"],
        stall_after_chunks=0,
        stall_s=10.0,
        name="cloud",
    )
    router = ModelRouter(local=local, cloud=cloud, state=state)

    state.cloud_breaker.trip(10.0)
    clock.advance(11.0)

    d_trial = router.decide("Explain gravity")
    assert d_trial.route == "cloud"
    assert d_trial.probe is True

    task = asyncio.create_task(_collect(router, d_trial, "Explain gravity"))
    await asyncio.sleep(0.02)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    calls_after_cancel = cloud.calls
    cloud.stall_after_chunks = None
    cloud.stall_s = 0.0

    # Without advancing the clock, the next request immediately gets a new trial to cloud.
    d_next = router.decide("Explain gravity")
    assert d_next.route == "cloud"
    out = await _collect(router, d_next, "Explain gravity")
    assert out == "cloud-ok"
    assert cloud.calls == calls_after_cancel + 1
    assert state.cloud_breaker.state == "closed"


def test_trip_not_shortened_by_subsequent_record_failure() -> None:
    clock = _FakeClock()
    breaker = CircuitBreaker(failure_threshold=3, cooldown_s=30.0, clock=clock)
    breaker.trip(3600.0)

    for _ in range(3):
        breaker.record_failure()

    clock.advance(3599.0)
    assert breaker.state == "open"
    assert breaker.allow() is False

    clock.advance(2.0)
    assert breaker.state == "half_open"
    assert breaker.allow() is True


def test_trip_not_shortened_by_permanent_failure() -> None:
    clock = _FakeClock()
    breaker = CircuitBreaker(failure_threshold=3, cooldown_s=30.0, clock=clock)
    breaker.trip(3600.0)

    breaker.record_failure(permanent=True)

    clock.advance(3599.0)
    assert breaker.state == "open"
    assert breaker.allow() is False


def test_decide_without_stream_recovers_after_trial_lease_expires() -> None:
    clock = _FakeClock()
    state = RouterState(failure_threshold=1, cooldown_s=10.0, clock=clock, trial_timeout_s=60.0)
    local = FakeLLM(chunks=["local-ok"], name="local")
    cloud = FakeLLM(chunks=["cloud-ok"], name="cloud")
    router = ModelRouter(local=local, cloud=cloud, state=state)

    state.cloud_breaker.trip(10.0)
    clock.advance(11.0)

    d_abandoned = router.decide("Explain gravity")
    assert d_abandoned.route == "cloud"
    assert d_abandoned.probe is True
    assert router.cloud_available() is False

    clock.advance(60.0)
    assert router.cloud_available() is True
    d_next = router.decide("Explain gravity")
    assert d_next.route == "cloud"


def test_release_trial_frees_slot() -> None:
    clock = _FakeClock()
    breaker = CircuitBreaker(failure_threshold=1, cooldown_s=10.0, clock=clock)
    breaker.record_failure()
    clock.advance(11.0)

    assert breaker.allow() is True
    assert breaker.allow() is False
    breaker.release_trial()
    assert breaker.allow() is True


def test_half_open_normal_success_closes_breaker() -> None:
    clock = _FakeClock()
    breaker = CircuitBreaker(failure_threshold=1, cooldown_s=10.0, clock=clock)
    breaker.record_failure()
    assert breaker.state == "open"

    clock.advance(11.0)
    assert breaker.allow() is True
    breaker.record_success()
    assert breaker.state == "closed"
    assert breaker.allow() is True
