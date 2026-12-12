"""Async LLM client abstractions, retry logic, Gemini/Ollama implementations, and test fake."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable
import logging
import re
from typing import Any, Protocol, runtime_checkable

from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types
import ollama

from companion.config import Settings

logger = logging.getLogger(__name__)

_TRANSIENT_HTTP_CODES = frozenset({429, 500, 503})
_PERMANENT_HTTP_CODES = frozenset({400, 401, 403, 404})
_VALID_CHAT_ROLES = frozenset({"user", "assistant"})


class LLMError(Exception):
    """Base exception for all LLM client failures."""


class LLMTransientError(LLMError):
    """Retryable LLM error (rate limits, server errors, timeouts, connection errors)."""


class LLMPermanentError(LLMError):
    """Non-retryable LLM error (bad requests, auth failures, missing models, invalid input)."""


class LLMQuotaExhaustedError(LLMPermanentError):
    """Non-retryable error raised when a provider's daily or long-term quota is exhausted."""

    def __init__(self, message: str, retry_after_s: float | None = None) -> None:
        """Store the truncated error message and optional retry delay in seconds."""
        super().__init__(message)
        self.retry_after_s = retry_after_s


@runtime_checkable
class LLMClient(Protocol):
    """Protocol implemented by all streaming/non-streaming LLM clients."""

    name: str

    def stream(
        self,
        messages: list[dict[str, str]],
        system: str | None = None,
    ) -> AsyncIterator[str]:
        """Yield response text chunks for the given conversation messages."""
        ...

    async def generate(
        self,
        messages: list[dict[str, str]],
        system: str | None = None,
    ) -> str:
        """Return the full response text by joining all streamed chunks."""
        ...


def _validate_messages(messages: list[dict[str, str]]) -> None:
    """Validate chat message list format, raising LLMPermanentError on invalid input."""
    if not isinstance(messages, list) or not messages:
        raise LLMPermanentError("messages must be a non-empty list of role/content dicts.")
    for idx, msg in enumerate(messages):
        if not isinstance(msg, dict):
            raise LLMPermanentError(f"messages[{idx}] must be a dict.")
        role = msg.get("role")
        content = msg.get("content")
        if role not in _VALID_CHAT_ROLES:
            raise LLMPermanentError(
                f"messages[{idx}] has invalid role {role!r}; expected 'user' or 'assistant'."
            )
        if not isinstance(content, str):
            raise LLMPermanentError(f"messages[{idx}]['content'] must be a string.")


async def _collect_stream(
    client: LLMClient,
    messages: list[dict[str, str]],
    system: str | None = None,
) -> str:
    """Consume an LLMClient's stream and return the joined text."""
    parts: list[str] = []
    async for chunk in client.stream(messages, system=system):
        parts.append(chunk)
    return "".join(parts)


async def stream_with_retry(
    make_stream: Callable[[], AsyncIterator[str]],
    max_retries: int = 2,
    base_delay: float = 0.5,
) -> AsyncIterator[str]:
    """Stream chunks from `make_stream()`, retrying transient errors before the first chunk.

    Retries ONLY on `LLMTransientError` and ONLY if no chunk has been yielded yet.
    Never retries `LLMPermanentError` and never catches or suppresses `asyncio.CancelledError`.
    """
    for attempt in range(max_retries + 1):
        yielded_any = False
        try:
            async for chunk in make_stream():
                yielded_any = True
                yield chunk
            return
        except asyncio.CancelledError:
            raise
        except LLMTransientError as exc:
            if yielded_any or attempt >= max_retries:
                raise
            delay = base_delay * (2**attempt)
            logger.warning(
                "Transient LLM error before first chunk (attempt %d/%d); retrying in %.2fs: %s",
                attempt + 1,
                max_retries + 1,
                delay,
                exc,
            )
            await asyncio.sleep(delay)


def _parse_retry_delay_s(raw_delay: Any) -> float | None:
    """Parse a Google RetryInfo `retryDelay` string (e.g. '9994s') into seconds."""
    if isinstance(raw_delay, (int, float)):
        return float(raw_delay)
    if not isinstance(raw_delay, str):
        return None
    match = re.match(r"^\s*(\d+(?:\.\d+)?)\s*s?\s*$", raw_delay, re.IGNORECASE)
    return float(match.group(1)) if match else None


def _inspect_gemini_429_details(details: Any) -> tuple[float | None, bool]:
    """Defensively extract `(retry_after_s, has_per_day_quota)` from Gemini error details."""
    retry_after_s: float | None = None
    has_per_day = False

    def _walk(node: Any) -> None:
        nonlocal retry_after_s, has_per_day
        if isinstance(node, dict):
            if "retryDelay" in node and retry_after_s is None:
                parsed = _parse_retry_delay_s(node.get("retryDelay"))
                if parsed is not None:
                    retry_after_s = parsed
            if "quotaId" in node and isinstance(node.get("quotaId"), str):
                if "perday" in node["quotaId"].lower():
                    has_per_day = True
            for val in node.values():
                _walk(val)
        elif isinstance(node, list):
            for item in node:
                _walk(item)

    try:
        _walk(details)
    except Exception:
        return None, False
    return retry_after_s, has_per_day


def classify_gemini_error(code: int | None, message: str, details: Any = None) -> LLMError:
    """Classify a Gemini API error, distinguishing daily quota exhaustion from transient 429s."""
    safe_msg = (message or "")[:200]
    if code != 429:
        return _classify_http_status(code, f"Gemini API error (code={code}): {safe_msg}")

    retry_after_s, has_per_day = _inspect_gemini_429_details(details)
    if "per day" in (message or "").lower():
        has_per_day = True

    if has_per_day or (retry_after_s is not None and retry_after_s > 60.0):
        return LLMQuotaExhaustedError(
            f"Gemini quota exhausted (code=429): {safe_msg}",
            retry_after_s=retry_after_s,
        )
    return LLMTransientError(f"Gemini rate limited (code=429): {safe_msg}")


def _classify_http_status(code: int | None, message: str) -> LLMError:
    """Map an HTTP status code to LLMTransientError or LLMPermanentError."""
    if code in _TRANSIENT_HTTP_CODES or (code is not None and 500 <= code < 600):
        return LLMTransientError(message)
    if code in _PERMANENT_HTTP_CODES:
        return LLMPermanentError(message)
    return LLMPermanentError(message)


async def _iter_with_chunk_timeouts(
    raw_stream: AsyncIterator[object],
    extract_text: Callable[[object], str | None],
    first_chunk_timeout_s: float,
    idle_timeout_s: float,
    provider_name: str,
) -> AsyncIterator[str]:
    """Yield non-empty text chunks, enforcing separate first-chunk and idle timeouts."""
    ait = aiter(raw_stream)
    got_first_chunk = False
    while True:
        timeout = idle_timeout_s if got_first_chunk else first_chunk_timeout_s
        try:
            async with asyncio.timeout(timeout):
                item = await anext(ait)
        except StopAsyncIteration:
            return
        except TimeoutError as exc:
            kind = "idle gap" if got_first_chunk else "first chunk"
            raise LLMTransientError(
                f"{provider_name} timed out waiting for {kind} after {timeout}s."
            ) from exc

        text = extract_text(item)
        if text:
            got_first_chunk = True
            yield text


class GeminiClient:
    """Async Gemini client backed by the `google-genai` SDK."""

    def __init__(
        self,
        api_key: str,
        model: str,
        first_chunk_timeout_s: float = 12.0,
        idle_timeout_s: float = 15.0,
        max_retries: int = 2,
    ) -> None:
        """Initialize the Gemini client with an API key, model name, and chunk timeouts."""
        if not api_key or not api_key.strip():
            raise LLMPermanentError("Gemini API key must not be empty.")
        if not model or not model.strip():
            raise LLMPermanentError("Gemini model name must not be empty.")
        self.name = model
        self.model = model
        self.first_chunk_timeout_s = first_chunk_timeout_s
        self.idle_timeout_s = idle_timeout_s
        self.max_retries = max_retries
        self._client = genai.Client(api_key=api_key)

    def _build_contents(self, messages: list[dict[str, str]]) -> list[genai_types.Content]:
        """Convert normalized chat messages into `google-genai` Content objects."""
        contents: list[genai_types.Content] = []
        for msg in messages:
            role = "model" if msg["role"] == "assistant" else "user"
            contents.append(
                genai_types.Content(
                    role=role,
                    parts=[genai_types.Part.from_text(text=msg["content"])],
                )
            )
        return contents

    async def _stream_once(
        self,
        messages: list[dict[str, str]],
        system: str | None = None,
    ) -> AsyncIterator[str]:
        """Execute a single Gemini streaming request with per-chunk timeouts and error mapping."""
        contents = self._build_contents(messages)
        config = (
            genai_types.GenerateContentConfig(system_instruction=system)
            if system is not None
            else None
        )
        try:
            async with asyncio.timeout(self.first_chunk_timeout_s):
                response_stream = await self._client.aio.models.generate_content_stream(
                    model=self.model,
                    contents=contents,
                    config=config,
                )
        except asyncio.CancelledError:
            raise
        except TimeoutError as exc:
            raise LLMTransientError(
                f"Gemini timed out opening stream after {self.first_chunk_timeout_s}s."
            ) from exc
        except genai_errors.APIError as exc:
            raise classify_gemini_error(
                getattr(exc, "code", None),
                str(getattr(exc, "message", None) or exc),
                getattr(exc, "details", None),
            ) from exc
        except (OSError, ConnectionError) as exc:
            raise LLMTransientError(f"Gemini connection error: {exc}") from exc

        try:
            async for text in _iter_with_chunk_timeouts(
                response_stream,
                lambda chunk: getattr(chunk, "text", None),
                first_chunk_timeout_s=self.first_chunk_timeout_s,
                idle_timeout_s=self.idle_timeout_s,
                provider_name="Gemini",
            ):
                yield text
        except asyncio.CancelledError:
            raise
        except genai_errors.APIError as exc:
            raise classify_gemini_error(
                getattr(exc, "code", None),
                str(getattr(exc, "message", None) or exc),
                getattr(exc, "details", None),
            ) from exc
        except (OSError, ConnectionError) as exc:
            raise LLMTransientError(f"Gemini connection error: {exc}") from exc

    async def stream(
        self,
        messages: list[dict[str, str]],
        system: str | None = None,
    ) -> AsyncIterator[str]:
        """Stream response chunks from Gemini with retry on pre-chunk transient errors."""
        _validate_messages(messages)
        logger.info("Starting Gemini stream with model=%s (messages=%d)", self.model, len(messages))
        async for chunk in stream_with_retry(
            lambda: self._stream_once(messages, system=system),
            max_retries=self.max_retries,
        ):
            yield chunk

    async def generate(
        self,
        messages: list[dict[str, str]],
        system: str | None = None,
    ) -> str:
        """Generate a complete response string from Gemini."""
        return await _collect_stream(self, messages, system=system)


class OllamaClient:
    """Async Ollama client for local chat streaming and embeddings."""

    def __init__(
        self,
        host: str,
        chat_model: str,
        embed_model: str,
        first_chunk_timeout_s: float = 30.0,
        idle_timeout_s: float = 15.0,
        max_retries: int = 2,
    ) -> None:
        """Initialize the Ollama async client with per-chunk timeouts."""
        if not host or not host.strip():
            raise LLMPermanentError("Ollama host must not be empty.")
        if not chat_model or not chat_model.strip():
            raise LLMPermanentError("Ollama chat_model must not be empty.")
        if not embed_model or not embed_model.strip():
            raise LLMPermanentError("Ollama embed_model must not be empty.")
        self.name = chat_model
        self.host = host
        self.chat_model = chat_model
        self.embed_model = embed_model
        self.first_chunk_timeout_s = first_chunk_timeout_s
        self.idle_timeout_s = idle_timeout_s
        self.max_retries = max_retries
        self._client = ollama.AsyncClient(host=host)

    def _build_messages(
        self,
        messages: list[dict[str, str]],
        system: str | None = None,
    ) -> list[dict[str, str]]:
        """Prepend an optional system message to the normalized message list."""
        payload = [{"role": msg["role"], "content": msg["content"]} for msg in messages]
        if system is not None:
            payload.insert(0, {"role": "system", "content": system})
        return payload

    def _map_ollama_error(self, exc: Exception) -> LLMError:
        """Translate Ollama SDK and network exceptions into LLMError subclasses."""
        if isinstance(exc, ollama.ResponseError):
            status_code = getattr(exc, "status_code", None)
            msg = str(exc)
            if status_code == 404 or "not found" in msg.lower():
                return LLMPermanentError(f"Ollama model or resource not found: {msg}")
            return _classify_http_status(status_code, f"Ollama response error: {msg}")
        if isinstance(exc, (TimeoutError, OSError, ConnectionError)):
            return LLMTransientError(f"Ollama connection/timeout error: {exc}")
        return LLMTransientError(f"Ollama transport error: {exc}")

    @staticmethod
    def _extract_chunk_content(chunk: object) -> str | None:
        """Extract text content from an Ollama chat stream chunk."""
        msg = getattr(chunk, "message", None)
        if msg is not None:
            return getattr(msg, "content", None)
        if isinstance(chunk, dict):
            return chunk.get("message", {}).get("content")
        return None

    async def _stream_once(
        self,
        messages: list[dict[str, str]],
        system: str | None = None,
    ) -> AsyncIterator[str]:
        """Execute a single Ollama streaming chat request with per-chunk timeouts."""
        payload = self._build_messages(messages, system=system)
        try:
            async with asyncio.timeout(self.first_chunk_timeout_s):
                response_stream = await self._client.chat(
                    model=self.chat_model,
                    messages=payload,
                    stream=True,
                )
        except asyncio.CancelledError:
            raise
        except TimeoutError as exc:
            raise LLMTransientError(
                f"Ollama timed out opening stream after {self.first_chunk_timeout_s}s."
            ) from exc
        except (ollama.ResponseError, OSError, ConnectionError) as exc:
            raise self._map_ollama_error(exc) from exc
        except Exception as exc:
            raise self._map_ollama_error(exc) from exc

        try:
            async for text in _iter_with_chunk_timeouts(
                response_stream,
                self._extract_chunk_content,
                first_chunk_timeout_s=self.first_chunk_timeout_s,
                idle_timeout_s=self.idle_timeout_s,
                provider_name="Ollama",
            ):
                yield text
        except asyncio.CancelledError:
            raise
        except LLMTransientError:
            raise
        except (ollama.ResponseError, OSError, ConnectionError) as exc:
            raise self._map_ollama_error(exc) from exc
        except Exception as exc:
            raise self._map_ollama_error(exc) from exc

    async def stream(
        self,
        messages: list[dict[str, str]],
        system: str | None = None,
    ) -> AsyncIterator[str]:
        """Stream response chunks from Ollama with retry on pre-chunk transient errors."""
        _validate_messages(messages)
        logger.info(
            "Starting Ollama stream with model=%s (messages=%d)",
            self.chat_model,
            len(messages),
        )
        async for chunk in stream_with_retry(
            lambda: self._stream_once(messages, system=system),
            max_retries=self.max_retries,
        ):
            yield chunk

    async def generate(
        self,
        messages: list[dict[str, str]],
        system: str | None = None,
    ) -> str:
        """Generate a complete response string from Ollama."""
        return await _collect_stream(self, messages, system=system)

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Compute embedding vectors for a list of texts using `embed_model`."""
        if not isinstance(texts, list) or not all(isinstance(t, str) for t in texts):
            raise LLMPermanentError("texts must be a list of strings.")
        if not texts:
            return []
        try:
            async with asyncio.timeout(self.first_chunk_timeout_s):
                response = await self._client.embed(model=self.embed_model, input=texts)
                embeddings = getattr(response, "embeddings", None)
                if embeddings is None and isinstance(response, dict):
                    embeddings = response.get("embeddings")
                return [list(vec) for vec in (embeddings or [])]
        except asyncio.CancelledError:
            raise
        except TimeoutError as exc:
            raise LLMTransientError(
                f"Ollama embed timed out after {self.first_chunk_timeout_s}s."
            ) from exc
        except (ollama.ResponseError, OSError, ConnectionError) as exc:
            raise self._map_ollama_error(exc) from exc
        except Exception as exc:
            raise self._map_ollama_error(exc) from exc

    async def is_available(self) -> bool:
        """Return True if the Ollama server responds quickly, False otherwise."""
        try:
            async with asyncio.timeout(2.0):
                await self._client.list()
            return True
        except asyncio.CancelledError:
            raise
        except Exception:
            return False


class FakeLLM:
    """Deterministic fake LLM client for testing streaming, retries, timeouts, and cancellation."""

    def __init__(
        self,
        chunks: list[str],
        delay_s: float = 0.0,
        fail_times: int = 0,
        fail_with: type[Exception] = LLMTransientError,
        fail_after_chunks: int | None = None,
        stall_after_chunks: int | None = None,
        stall_s: float = 0.0,
        first_chunk_timeout_s: float = 12.0,
        idle_timeout_s: float = 15.0,
        name: str = "fake",
        available: bool = True,
        max_retries: int = 2,
    ) -> None:
        """Configure fake chunks, delays, stalls, timeouts, and simulated failures."""
        self.chunks = list(chunks)
        self.delay_s = delay_s
        self.fail_times = fail_times
        self.fail_with = fail_with
        self.fail_after_chunks = fail_after_chunks
        self.stall_after_chunks = stall_after_chunks
        self.stall_s = stall_s
        self.first_chunk_timeout_s = first_chunk_timeout_s
        self.idle_timeout_s = idle_timeout_s
        self.name = name
        self.available = available
        self.max_retries = max_retries
        self.calls = 0
        self.last_messages: list[dict[str, str]] | None = None

    async def _raw_stream(self) -> AsyncIterator[str]:
        """Yield raw chunks while injecting configured failures and mid-stream stalls."""
        self.calls += 1
        should_fail = self.calls <= self.fail_times

        if should_fail and self.fail_after_chunks is None:
            raise self.fail_with("Simulated failure before first chunk.")

        for idx, chunk in enumerate(self.chunks):
            if should_fail and self.fail_after_chunks is not None and idx >= self.fail_after_chunks:
                raise self.fail_with(f"Simulated failure after {idx} chunks.")
            if self.stall_after_chunks is not None and idx == self.stall_after_chunks and self.stall_s > 0:
                await asyncio.sleep(self.stall_s)
            elif self.delay_s > 0:
                await asyncio.sleep(self.delay_s)
            yield chunk

        if (
            self.stall_after_chunks is not None
            and self.stall_after_chunks >= len(self.chunks)
            and self.stall_s > 0
        ):
            await asyncio.sleep(self.stall_s)

        if should_fail and self.fail_after_chunks is not None and self.fail_after_chunks >= len(self.chunks):
            raise self.fail_with("Simulated failure after all chunks.")

    async def _stream_once(
        self,
        messages: list[dict[str, str]],
        system: str | None = None,
    ) -> AsyncIterator[str]:
        """Run one simulated stream attempt with per-chunk timeout enforcement."""
        del messages, system
        async for text in _iter_with_chunk_timeouts(
            self._raw_stream(),
            lambda chunk: chunk if isinstance(chunk, str) else None,
            first_chunk_timeout_s=self.first_chunk_timeout_s,
            idle_timeout_s=self.idle_timeout_s,
            provider_name=self.name,
        ):
            yield text

    async def stream(
        self,
        messages: list[dict[str, str]],
        system: str | None = None,
    ) -> AsyncIterator[str]:
        """Stream configured chunks using `stream_with_retry`."""
        _validate_messages(messages)
        self.last_messages = [dict(msg) for msg in messages]
        async for chunk in stream_with_retry(
            lambda: self._stream_once(messages, system=system),
            max_retries=self.max_retries,
        ):
            yield chunk

    async def generate(
        self,
        messages: list[dict[str, str]],
        system: str | None = None,
    ) -> str:
        """Return all configured chunks joined as a single string."""
        return await _collect_stream(self, messages, system=system)

    async def is_available(self) -> bool:
        """Return the configured availability flag for router health checks."""
        return self.available


def build_clients(settings: Settings) -> tuple[GeminiClient, OllamaClient]:
    """Construct `(GeminiClient, OllamaClient)` from validated application settings."""
    gemini = GeminiClient(
        api_key=settings.gemini_api_key,
        model=settings.gemini_model,
    )
    ollama_client = OllamaClient(
        host=settings.ollama_host,
        chat_model=settings.ollama_chat_model,
        embed_model=settings.ollama_embed_model,
    )
    return gemini, ollama_client
