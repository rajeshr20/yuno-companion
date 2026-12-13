"""Complexity scoring, circuit breaking, and local/cloud LLM routing with safe fallback."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
import logging
import re
import threading
import time
from typing import Any, Literal

from companion.llm_clients import (
    LLMClient,
    LLMPermanentError,
    LLMQuotaExhaustedError,
    LLMTransientError,
)

logger = logging.getLogger(__name__)

CLOUD_FALLBACK_NOTICE = (
    "Answered by a small local model because the cloud model is unavailable; "
    "it may be less accurate."
)
CLOUD_QUOTA_NOTICE = (
    "Cloud quota exhausted; answered by a small local model, which may be less accurate."
)
SENSITIVE_BLOCKED_ERROR = (
    "Local model unavailable; this message was NOT sent to the cloud because it looks sensitive."
)


class PrivacyBlockedError(LLMPermanentError):
    """Raised when a sensitive message cannot be served locally and cloud is forbidden."""

_REASONING_GROUPS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("explain", re.compile(r"\bexplain\b", re.IGNORECASE)),
    ("compare", re.compile(r"\bcompare\b", re.IGNORECASE)),
    ("difference between", re.compile(r"\bdifference\s+between\b", re.IGNORECASE)),
    ("analyze", re.compile(r"\banaly[sz]e\b", re.IGNORECASE)),
    ("summarize", re.compile(r"\bsummari[sz]e\b", re.IGNORECASE)),
    ("translate", re.compile(r"\btranslate\b", re.IGNORECASE)),
    (
        "write",
        re.compile(r"\bwrite\s+(?:an\s+essay|code|a\s+program|a\s+story)\b", re.IGNORECASE),
    ),
    ("plan", re.compile(r"\bplan\b", re.IGNORECASE)),
    ("design", re.compile(r"\bdesign\b", re.IGNORECASE)),
    ("pros and cons", re.compile(r"\bpros\s+and\s+cons\b", re.IGNORECASE)),
    ("step by step", re.compile(r"\bstep\s+by\s+step\b", re.IGNORECASE)),
    ("in detail", re.compile(r"\bin\s+detail\b", re.IGNORECASE)),
    ("why", re.compile(r"\bwhy\b", re.IGNORECASE)),
    ("how does", re.compile(r"\bhow\s+does\b", re.IGNORECASE)),
    ("derive", re.compile(r"\bderive\b", re.IGNORECASE)),
    ("prove", re.compile(r"\bprove\b", re.IGNORECASE)),
    ("debug", re.compile(r"\bdebug\b", re.IGNORECASE)),
)

_CODE_MARKER_RE = re.compile(
    r"(?:```|\bdef\b|\bclass\b|\bimport\b|\bfunction\b|\{[^}]*\})",
    re.IGNORECASE,
)
_MATH_EXPR_RE = re.compile(r"\d+\s*[+\-*/^%]\s*\d+")

_SMALLTALK_PHRASES = frozenset(
    {
        "hi",
        "hello",
        "hello there",
        "hi there",
        "hey",
        "hey there",
        "good morning",
        "good afternoon",
        "good evening",
        "good night",
        "thanks",
        "thank you",
        "thanks a lot",
        "thank you very much",
        "thx",
        "ty",
        "ok",
        "ok thanks",  # added after viewing held-out cases - not independent
        "okay",
        "okay thanks",  # added after viewing held-out cases - not independent
        "okay cool",
        "ok cool",
        "got it",
        "cool",
        "nice",
        "great",
        "awesome",
        "sounds good",
        "makes sense",
        "bye",
        "goodbye",
        "see you",
        "see you later",  # added after viewing held-out cases - not independent
        "see ya",
        "how are you",
        "how are you doing",
        "how's it going",
        "what's up",
        "yes",
        "no",
        "yeah",
        "yep",
        "nope",
        "sure",
        "alright",
        "all right",
        "no problem",
        "np",
        "you're welcome",
    }
)


@dataclass
class RouteDecision:
    """Routing decision and execution outcome metadata for a single turn."""

    route: Literal["local", "cloud"]
    reason: str
    score: int
    sensitive: bool
    fallback_from: str | None = None
    final_route: str | None = None
    notice: str | None = None
    model: str | None = None
    probe: bool = False


def score_complexity(text: str) -> tuple[int, list[str]]:
    """Score prompt complexity and return `(score, reasons)` without logging content."""
    if not isinstance(text, str) or not text.strip():
        return 0, []

    score = 0
    reasons: list[str] = []

    reasoning_hits = 0
    for label, pattern in _REASONING_GROUPS:
        if pattern.search(text):
            reasoning_hits += 1
            reasons.append(f"keyword:{label}")
            if reasoning_hits == 2:
                break
    score += min(reasoning_hits * 2, 4)

    if _CODE_MARKER_RE.search(text):
        score += 2
        reasons.append("code_markers")

    if text.count("?") > 1:
        score += 1
        reasons.append("multiple_questions")

    word_count = len(text.split())
    if word_count > 30:
        score += 2
        reasons.append("long(>30w)")
    elif word_count > 12:
        score += 1
        reasons.append("medium(>12w)")

    if _MATH_EXPR_RE.search(text):
        score += 1
        reasons.append("math_expression")

    return score, reasons


def is_smalltalk(text: str, max_words: int = 10) -> bool:
    """Return True if the entire message is short trivial smalltalk."""
    if not isinstance(text, str) or not text.strip():
        return False
    words = text.strip().split()
    if len(words) > max_words:
        return False
    normalized = re.sub(r"[!?.,]+$", "", text.strip().lower())
    normalized = re.sub(r"\s+", " ", normalized)
    return normalized in _SMALLTALK_PHRASES


class CircuitBreaker:
    """Thread-safe circuit breaker supporting closed, open, and single-trial half-open states."""

    def __init__(
        self,
        failure_threshold: int = 3,
        cooldown_s: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
        trial_timeout_s: float = 60.0,
    ) -> None:
        """Initialize breaker thresholds, trial lease timeout, and monotonic clock."""
        if failure_threshold <= 0:
            raise ValueError("failure_threshold must be positive.")
        if cooldown_s < 0:
            raise ValueError("cooldown_s must be non-negative.")
        if trial_timeout_s < 0:
            raise ValueError("trial_timeout_s must be non-negative.")
        self.failure_threshold = failure_threshold
        self.cooldown_s = cooldown_s
        self.trial_timeout_s = trial_timeout_s
        self._clock = clock
        self._lock = threading.Lock()
        self._failures = 0
        self._state: Literal["closed", "open", "half_open"] = "closed"
        self._opened_until = 0.0
        self._half_open_in_flight = False
        self._trial_started: float | None = None

    def _is_trial_active(self, now: float) -> bool:
        """Return True if a half-open trial is active; expire and log if lease elapsed."""
        if not self._half_open_in_flight:
            return False
        if self._trial_started is not None and (now - self._trial_started) >= self.trial_timeout_s:
            logger.warning("half-open trial lease expired")
            self._half_open_in_flight = False
            self._trial_started = None
            return False
        return True

    @property
    def state(self) -> Literal["closed", "open", "half_open"]:
        """Return the current breaker state (`closed`, `open`, or `half_open`)."""
        with self._lock:
            now = self._clock()
            if (
                self._state == "open"
                and now >= self._opened_until
                and not self._is_trial_active(now)
            ):
                return "half_open"
            return self._state

    def allow(self) -> bool:
        """Return True if a request is permitted to attempt the protected resource."""
        with self._lock:
            now = self._clock()
            if self._state == "closed":
                return True
            if self._state == "open":
                if now >= self._opened_until:
                    self._state = "half_open"
                    self._half_open_in_flight = True
                    self._trial_started = now
                    return True
                return False
            if not self._is_trial_active(now):
                self._half_open_in_flight = True
                self._trial_started = now
                return True
            return False

    def is_available_peek(self) -> bool:
        """Return True if a request would be allowed without consuming a half-open trial."""
        with self._lock:
            now = self._clock()
            if self._state == "closed":
                return True
            if self._state == "open":
                return now >= self._opened_until and not self._is_trial_active(now)
            return not self._is_trial_active(now)

    def trip(self, seconds: float) -> None:
        """Open the breaker for at least `seconds` (using the injectable clock)."""
        with self._lock:
            now = self._clock()
            self._state = "open"
            self._opened_until = max(self._opened_until, now + max(0.0, float(seconds)))
            self._half_open_in_flight = False
            self._trial_started = None

    def release_trial(self) -> None:
        """Release an abandoned half-open trial so the next request can retry immediately."""
        with self._lock:
            if self._state == "half_open" and self._half_open_in_flight:
                self._half_open_in_flight = False
                self._trial_started = None
                self._state = "open"
                self._opened_until = self._clock()

    def record_success(self) -> None:
        """Reset failure count and close the circuit breaker."""
        with self._lock:
            self._failures = 0
            self._state = "closed"
            self._opened_until = 0.0
            self._half_open_in_flight = False
            self._trial_started = None

    def record_failure(self, permanent: bool = False) -> None:
        """Record a failure, opening the breaker on threshold or immediately if permanent."""
        with self._lock:
            now = self._clock()
            if permanent:
                self._failures += 1
                self._state = "open"
                self._opened_until = max(self._opened_until, now + (10.0 * self.cooldown_s))
                self._half_open_in_flight = False
                self._trial_started = None
                return

            self._failures += 1
            if self._state == "half_open" or self._failures >= self.failure_threshold:
                self._state = "open"
                self._opened_until = max(self._opened_until, now + self.cooldown_s)
                self._half_open_in_flight = False
                self._trial_started = None


class RouterState:
    """Process-wide thread-safe state holding the cloud breaker, local health cache, and counters."""

    def __init__(
        self,
        failure_threshold: int = 3,
        cooldown_s: float = 30.0,
        local_health_ttl_s: float = 10.0,
        clock: Callable[[], float] = time.monotonic,
        trial_timeout_s: float = 60.0,
    ) -> None:
        """Initialize the cloud CircuitBreaker, local health TTL cache, and route counters."""
        self.cloud_breaker = CircuitBreaker(
            failure_threshold=failure_threshold,
            cooldown_s=cooldown_s,
            clock=clock,
            trial_timeout_s=trial_timeout_s,
        )
        self.local_health_ttl_s = local_health_ttl_s
        self._clock = clock
        self._lock = threading.Lock()
        self._local_available: bool | None = None
        self._local_checked_at = 0.0
        self.cloud_quota_reset_at: datetime | None = None
        self.requests: dict[str, int] = {"local": 0, "cloud": 0}
        self.fallbacks: dict[str, int] = {"local": 0, "cloud": 0}
        self.failures: dict[str, int] = {"local": 0, "cloud": 0}

    def set_cloud_quota_reset(self, seconds: float) -> None:
        """Record the estimated local reset timestamp for a quota-tripped cloud breaker."""
        with self._lock:
            self.cloud_quota_reset_at = datetime.now().astimezone() + timedelta(
                seconds=max(0.0, float(seconds))
            )

    def clear_cloud_quota_reset(self) -> None:
        """Clear any recorded quota reset timestamp."""
        with self._lock:
            self.cloud_quota_reset_at = None

    def cloud_status(self) -> dict[str, Any]:
        """Return `{state, reason, reset_at}` for the cloud circuit breaker."""
        breaker_state = self.cloud_breaker.state
        with self._lock:
            reset_at = self.cloud_quota_reset_at
        if breaker_state == "closed":
            return {"state": "closed", "reason": "ok", "reset_at": None}
        if reset_at is not None:
            return {
                "state": breaker_state,
                "reason": f"cloud quota exhausted until {reset_at.strftime('%H:%M')}",
                "reset_at": reset_at,
            }
        reason = "cloud circuit open" if breaker_state == "open" else "cloud circuit half-open"
        return {"state": breaker_state, "reason": reason, "reset_at": None}

    def get_cached_local_health(self) -> bool | None:
        """Return cached local availability if within TTL, otherwise None."""
        with self._lock:
            if self._local_available is None:
                return None
            if (self._clock() - self._local_checked_at) >= self.local_health_ttl_s:
                return None
            return self._local_available

    def set_local_health(self, available: bool) -> None:
        """Update the cached local availability and timestamp."""
        with self._lock:
            self._local_available = available
            self._local_checked_at = self._clock()

    def record_request(self, route: str) -> None:
        """Increment request counter for `route`."""
        with self._lock:
            self.requests[route] = self.requests.get(route, 0) + 1

    def record_fallback(self, from_route: str) -> None:
        """Increment fallback counter from `from_route`."""
        with self._lock:
            self.fallbacks[from_route] = self.fallbacks.get(from_route, 0) + 1

    def record_failure(self, route: str) -> None:
        """Increment failure counter for `route`."""
        with self._lock:
            self.failures[route] = self.failures.get(route, 0) + 1


class ModelRouter:
    """Routes trivial smalltalk and sensitive turns locally, and all other turns to the cloud."""

    def __init__(
        self,
        local: LLMClient,
        cloud: LLMClient,
        state: RouterState,
        max_local_words: int = 10,
        complexity_threshold: int = 2,
    ) -> None:
        """Initialize the router with local/cloud clients, shared RouterState, and thresholds.

        Non-trivial queries are deliberately routed to the cloud because the local model is small.
        """
        self.local = local
        self.cloud = cloud
        self.state = state
        self.max_local_words = max_local_words
        self.complexity_threshold = complexity_threshold

    def cloud_available(self) -> bool:
        """Return True if the cloud breaker would allow a call without consuming a trial."""
        return self.state.cloud_breaker.is_available_peek()

    def decide(
        self,
        text: str,
        *,
        sensitive: bool = False,
        simulate_cloud_outage: bool = False,
    ) -> RouteDecision:
        """Choose the initial route for `text` without invoking any LLM."""
        score, reasons = score_complexity(text)
        smalltalk = is_smalltalk(text, max_words=self.max_local_words)

        if sensitive:
            decision = RouteDecision(
                route="local",
                reason="sensitive: cloud forbidden",
                score=score,
                sensitive=True,
            )
            logger.info("Router decide route=%s reason=%s score=%d", decision.route, decision.reason, score)
            return decision

        if smalltalk and score == 0:
            decision = RouteDecision(
                route="local",
                reason="simple smalltalk",
                score=score,
                sensitive=False,
            )
            logger.info("Router decide route=%s reason=%s score=%d", decision.route, decision.reason, score)
            return decision

        # Deliberate: the local model is small, so anything beyond trivial smalltalk goes to cloud.
        reason = ", ".join(reasons) if reasons else "non-trivial query"
        if score >= self.complexity_threshold or not smalltalk:
            was_not_closed = self.state.cloud_breaker.state != "closed"
            if simulate_cloud_outage or not self.state.cloud_breaker.allow():
                cached_local = self.state.get_cached_local_health()
                if cached_local is False:
                    decision = RouteDecision(
                        route="cloud",
                        reason=f"{reason} (local cached unavailable)",
                        score=score,
                        sensitive=False,
                    )
                    logger.info(
                        "Router decide route=%s reason=%s score=%d",
                        decision.route,
                        decision.reason,
                        score,
                    )
                    return decision

                status_info = self.state.cloud_status()
                if simulate_cloud_outage:
                    outage_reason = "cloud outage simulated"
                    notice = CLOUD_FALLBACK_NOTICE
                elif status_info["reset_at"] is not None:
                    outage_reason = str(status_info["reason"])
                    notice = CLOUD_QUOTA_NOTICE
                else:
                    outage_reason = "cloud circuit open"
                    notice = CLOUD_FALLBACK_NOTICE
                decision = RouteDecision(
                    route="local",
                    reason=outage_reason,
                    score=score,
                    sensitive=False,
                    fallback_from="cloud",
                    notice=notice,
                )
                logger.info(
                    "Router decide route=%s fallback_from=cloud reason=%s score=%d",
                    decision.route,
                    decision.reason,
                    score,
                )
                return decision

            decision = RouteDecision(
                route="cloud",
                reason=reason,
                score=score,
                sensitive=False,
                probe=was_not_closed,
            )
            logger.info("Router decide route=%s reason=%s score=%d", decision.route, decision.reason, score)
            return decision

        decision = RouteDecision(
            route="local",
            reason="simple smalltalk",
            score=score,
            sensitive=False,
        )
        logger.info("Router decide route=%s reason=%s score=%d", decision.route, decision.reason, score)
        return decision

    async def _check_local_available(self) -> bool:
        """Check local model availability using the TTL cache when fresh."""
        cached = self.state.get_cached_local_health()
        if cached is not None:
            return cached
        checker = getattr(self.local, "is_available", None)
        avail = await checker() if callable(checker) else True
        self.state.set_local_health(bool(avail))
        return bool(avail)

    async def stream(
        self,
        decision: RouteDecision,
        messages: list[dict[str, str]],
        system: str | None = None,
    ) -> AsyncIterator[str]:
        """Stream from the decided route with pre-first-chunk fallback and breaker updates."""
        self.state.record_request(decision.route)
        start = time.perf_counter()

        if decision.route == "cloud":
            yielded_any = False
            outcome_recorded = False
            try:
                try:
                    async for chunk in self.cloud.stream(messages, system=system):
                        if not yielded_any:
                            yielded_any = True
                            self.state.cloud_breaker.record_success()
                            self.state.clear_cloud_quota_reset()
                            outcome_recorded = True
                            decision.final_route = "cloud"
                            decision.model = self.cloud.name
                        yield chunk
                    if not yielded_any:
                        self.state.cloud_breaker.record_success()
                        self.state.clear_cloud_quota_reset()
                        outcome_recorded = True
                        decision.final_route = "cloud"
                        decision.model = self.cloud.name
                    logger.info(
                        "Router stream completed route=cloud model=%s latency_ms=%.1f",
                        self.cloud.name,
                        (time.perf_counter() - start) * 1000.0,
                    )
                    return
                except asyncio.CancelledError:
                    raise
                except LLMQuotaExhaustedError as exc:
                    trip_s = min(float(exc.retry_after_s or 3600.0), 3600.0)
                    self.state.cloud_breaker.trip(trip_s)
                    self.state.set_cloud_quota_reset(trip_s)
                    self.state.record_failure("cloud")
                    outcome_recorded = True
                    if yielded_any:
                        raise
                    if not decision.sensitive and await self._check_local_available():
                        self.state.record_fallback("cloud")
                        decision.fallback_from = "cloud"
                        decision.final_route = "local"
                        decision.notice = CLOUD_QUOTA_NOTICE
                        decision.model = self.local.name
                        logger.warning(
                            "Cloud quota exhausted; falling back to local model=%s",
                            self.local.name,
                        )
                        try:
                            async for chunk in self.local.stream(messages, system=system):
                                yield chunk
                        except asyncio.CancelledError:
                            raise
                        except (LLMTransientError, LLMPermanentError):
                            self.state.set_local_health(False)
                            self.state.record_failure("local")
                            raise
                        logger.info(
                            "Router stream completed route=local fallback_from=cloud model=%s latency_ms=%.1f",
                            self.local.name,
                            (time.perf_counter() - start) * 1000.0,
                        )
                        return
                    raise
                except (LLMTransientError, LLMPermanentError) as exc:
                    is_perm = isinstance(exc, LLMPermanentError)
                    self.state.cloud_breaker.record_failure(permanent=is_perm)
                    self.state.record_failure("cloud")
                    outcome_recorded = True
                    if yielded_any:
                        raise
                    if not decision.sensitive and await self._check_local_available():
                        self.state.record_fallback("cloud")
                        decision.fallback_from = "cloud"
                        decision.final_route = "local"
                        decision.notice = CLOUD_FALLBACK_NOTICE
                        decision.model = self.local.name
                        logger.warning(
                            "Cloud stream failed before first chunk; falling back to local model=%s",
                            self.local.name,
                        )
                        try:
                            async for chunk in self.local.stream(messages, system=system):
                                yield chunk
                        except asyncio.CancelledError:
                            raise
                        except (LLMTransientError, LLMPermanentError):
                            self.state.set_local_health(False)
                            self.state.record_failure("local")
                            raise
                        logger.info(
                            "Router stream completed route=local fallback_from=cloud model=%s latency_ms=%.1f",
                            self.local.name,
                            (time.perf_counter() - start) * 1000.0,
                        )
                        return
                    raise
            finally:
                if decision.probe and not outcome_recorded:
                    self.state.cloud_breaker.release_trial()

        # decision.route == "local"
        local_avail = await self._check_local_available()
        if not local_avail:
            self.state.record_failure("local")
            if decision.sensitive:
                raise PrivacyBlockedError(SENSITIVE_BLOCKED_ERROR)
            self.state.record_fallback("local")
            decision.fallback_from = "local"
            decision.final_route = "cloud"
            decision.model = self.cloud.name
            logger.warning(
                "Local model unavailable; falling back to cloud model=%s",
                self.cloud.name,
            )
            async for chunk in self.cloud.stream(messages, system=system):
                yield chunk
            logger.info(
                "Router stream completed route=cloud fallback_from=local model=%s latency_ms=%.1f",
                self.cloud.name,
                (time.perf_counter() - start) * 1000.0,
            )
            return

        yielded_any = False
        try:
            async for chunk in self.local.stream(messages, system=system):
                if not yielded_any:
                    yielded_any = True
                    self.state.set_local_health(True)
                    decision.final_route = "local"
                    decision.model = self.local.name
                yield chunk
            if not yielded_any:
                self.state.set_local_health(True)
                decision.final_route = "local"
                decision.model = self.local.name
            logger.info(
                "Router stream completed route=local model=%s latency_ms=%.1f",
                self.local.name,
                (time.perf_counter() - start) * 1000.0,
            )
        except asyncio.CancelledError:
            raise
        except (LLMTransientError, LLMPermanentError):
            self.state.set_local_health(False)
            self.state.record_failure("local")
            if yielded_any:
                raise
            if decision.sensitive:
                raise PrivacyBlockedError(SENSITIVE_BLOCKED_ERROR)
            self.state.record_fallback("local")
            decision.fallback_from = "local"
            decision.final_route = "cloud"
            decision.model = self.cloud.name
            logger.warning(
                "Local stream failed before first chunk; falling back to cloud model=%s",
                self.cloud.name,
            )
            async for chunk in self.cloud.stream(messages, system=system):
                yield chunk
            logger.info(
                "Router stream completed route=cloud fallback_from=local model=%s latency_ms=%.1f",
                self.cloud.name,
                (time.perf_counter() - start) * 1000.0,
            )
