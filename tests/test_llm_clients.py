"""Unit tests for companion.llm_clients using FakeLLM (no network)."""

from __future__ import annotations

import asyncio

import pytest

from companion.llm_clients import (
    FakeLLM,
    GeminiClient,
    LLMPermanentError,
    LLMTransientError,
    OllamaClient,
)

SAMPLE_MESSAGES = [{"role": "user", "content": "Hello"}]


async def test_streams_all_chunks_in_order() -> None:
    llm = FakeLLM(chunks=["Hello", ", ", "world", "!"])
    collected = [chunk async for chunk in llm.stream(SAMPLE_MESSAGES)]
    assert collected == ["Hello", ", ", "world", "!"]
    assert await llm.generate(SAMPLE_MESSAGES) == "Hello, world!"


async def test_transient_failure_before_first_chunk_retries_and_succeeds() -> None:
    llm = FakeLLM(
        chunks=["ok", "ay"],
        fail_times=1,
        fail_with=LLMTransientError,
    )
    collected = [chunk async for chunk in llm.stream(SAMPLE_MESSAGES)]
    assert collected == ["ok", "ay"]
    assert llm.calls == 2


async def test_permanent_failure_is_not_retried() -> None:
    llm = FakeLLM(
        chunks=["never"],
        fail_times=3,
        fail_with=LLMPermanentError,
    )
    with pytest.raises(LLMPermanentError):
        async for _ in llm.stream(SAMPLE_MESSAGES):
            pass
    assert llm.calls == 1


async def test_failure_after_chunk_yielded_is_not_retried() -> None:
    llm = FakeLLM(
        chunks=["first", "second"],
        fail_times=2,
        fail_with=LLMTransientError,
        fail_after_chunks=1,
    )
    received: list[str] = []
    with pytest.raises(LLMTransientError):
        async for chunk in llm.stream(SAMPLE_MESSAGES):
            received.append(chunk)

    assert received == ["first"]
    assert llm.calls == 1


async def test_gives_up_after_max_retries_and_raises_transient_error() -> None:
    llm = FakeLLM(
        chunks=["never"],
        fail_times=5,
        fail_with=LLMTransientError,
    )
    with pytest.raises(LLMTransientError):
        async for _ in llm.stream(SAMPLE_MESSAGES):
            pass
    assert llm.calls == 3  # initial attempt + 2 retries


async def test_cancelling_consuming_task_raises_cancelled_error() -> None:
    llm = FakeLLM(chunks=["a", "b", "c", "d"], delay_s=0.1)
    received: list[str] = []

    async def consume() -> None:
        async for chunk in llm.stream(SAMPLE_MESSAGES):
            received.append(chunk)

    task = asyncio.create_task(consume())
    await asyncio.sleep(0.15)
    task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await task


async def test_long_stream_exceeding_idle_timeout_in_total_completes() -> None:
    chunks = [f"c{i}" for i in range(20)]
    llm = FakeLLM(
        chunks=chunks,
        delay_s=0.05,
        first_chunk_timeout_s=0.2,
        idle_timeout_s=0.2,
    )
    collected = [chunk async for chunk in llm.stream(SAMPLE_MESSAGES)]
    assert collected == chunks


async def test_clients_expose_max_retries_and_fake_zero_retries() -> None:
    ollama_client = OllamaClient(
        host="http://localhost:11434",
        chat_model="qwen2.5:0.5b",
        embed_model="nomic-embed-text",
    )
    gemini_client = GeminiClient(api_key="test-key", model="gemini-2.5-flash")
    fake_default = FakeLLM(chunks=["ok"])

    assert isinstance(ollama_client.max_retries, int)
    assert ollama_client.max_retries == 2
    assert isinstance(gemini_client.max_retries, int)
    assert gemini_client.max_retries == 2
    assert isinstance(fake_default.max_retries, int)
    assert fake_default.max_retries == 2

    fake_no_retry = FakeLLM(
        chunks=["never"],
        fail_times=5,
        fail_with=LLMTransientError,
        max_retries=0,
    )
    with pytest.raises(LLMTransientError):
        async for _ in fake_no_retry.stream(SAMPLE_MESSAGES):
            pass
    assert fake_no_retry.calls == 1


async def test_no_first_chunk_within_first_chunk_timeout_raises_transient_error() -> None:
    llm = FakeLLM(
        chunks=["late"],
        delay_s=0.4,
        first_chunk_timeout_s=0.1,
        idle_timeout_s=0.2,
    )
    with pytest.raises(LLMTransientError):
        async for _ in llm.stream(SAMPLE_MESSAGES):
            pass
    assert llm.calls == 3


async def test_stall_longer_than_idle_timeout_after_chunks_raises_and_is_not_retried() -> None:
    llm = FakeLLM(
        chunks=["a", "b", "c"],
        delay_s=0.01,
        stall_after_chunks=2,
        stall_s=0.4,
        first_chunk_timeout_s=0.2,
        idle_timeout_s=0.1,
    )
    received: list[str] = []
    with pytest.raises(LLMTransientError):
        async for chunk in llm.stream(SAMPLE_MESSAGES):
            received.append(chunk)

    assert received == ["a", "b"]
    assert llm.calls == 1
