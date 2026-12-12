"""Unit, concurrency, and optional Ollama integration tests for companion.memory."""

from __future__ import annotations

import asyncio
from contextlib import closing
from pathlib import Path
import sqlite3

import numpy as np
import pytest

from companion.config import get_settings
from companion.database import Database
from companion.llm_clients import FakeLLM, OllamaClient
from companion.memory import (
    Fact,
    FakeEmbedder,
    LLMFactExtractor,
    MemoryStore,
    RuleFactExtractor,
    VectorIndex,
    extract_facts,
    is_sensitive,
)


@pytest.mark.parametrize(
    ("text", "expected_key", "expected_value"),
    [
        ("my name is Rajesh", "name", "Rajesh"),
        ("call me Priya", "name", "Priya"),
        ("I am called Sam", "name", "Sam"),
        ("I live in Chennai", "city", "Chennai"),
        ("I stay in Pune", "city", "Pune"),
        ("I am based in Hyderabad", "city", "Hyderabad"),
        ("I moved to Bangalore", "city", "Bangalore"),
        ("I moved from Delhi to Mumbai", "city", "Mumbai"),
        ("I'm vegetarian", "diet", "vegetarian"),
        ("I am vegan", "diet", "vegan"),
        ("I work at Acme Corp", "workplace", "Acme Corp"),
        ("I work for Google", "workplace", "Google"),
        ("I work as a software engineer", "job_title", "software engineer"),
        ("my favourite color is blue", "favorite_color", "blue"),
        ("my favorite food is dosa", "favorite_food", "dosa"),
        ("my sister's name is Ananya", "sister_name", "Ananya"),
        ("Actually my name is Rajesh, not Rakesh", "name", "Rajesh"),
        ("No, I live in Pune", "city", "Pune"),
    ],
)
def test_rule_extractor_persistent_facts(
    text: str,
    expected_key: str,
    expected_value: str,
) -> None:
    extractor = RuleFactExtractor()
    facts = extractor.extract(text)
    assert facts is not None
    assert len(facts) == 1
    assert facts[0].key == expected_key
    assert facts[0].value == expected_value
    assert facts[0].scope == "persistent"
    assert facts[0].action == "set"


@pytest.mark.parametrize(
    ("text", "expected_key"),
    [
        ("forget my name", "name"),
        ("forget where I live", "city"),
        ("delete my diet from memory", "diet"),
    ],
)
def test_rule_extractor_forget_facts(text: str, expected_key: str) -> None:
    extractor = RuleFactExtractor()
    facts = extractor.extract(text)
    assert facts is not None
    assert len(facts) == 1
    assert facts[0].key == expected_key
    assert facts[0].action == "forget"


@pytest.mark.parametrize(
    "text",
    [
        "I am tired today",
        "I'm hungry right now",
        "I'm busy at the moment",
        "I am stressed this week",
        "I'm currently in a hurry",
    ],
)
def test_rule_extractor_temporary_facts(text: str) -> None:
    extractor = RuleFactExtractor()
    facts = extractor.extract(text)
    assert facts is not None
    assert len(facts) == 1
    assert facts[0].key == "state"
    assert facts[0].scope == "temporary"


@pytest.mark.parametrize(
    "text",
    [
        "What's my name?",
        "Where do I live?",
        "Do I have any reminders?",
        "How are you?",
    ],
)
def test_rule_extractor_questions_never_produce_facts(text: str) -> None:
    assert RuleFactExtractor().extract(text) == []


@pytest.mark.parametrize(
    "text",
    [
        "I prefer quiet mornings with tea",
        "My weekend routine usually starts early",
        "I am learning Rust lately",
    ],
)
def test_rule_extractor_ambiguous_first_person_returns_none(text: str) -> None:
    assert RuleFactExtractor().extract(text) is None


@pytest.mark.parametrize(
    "text",
    [
        "my password is hunter2",
        "here is my otp 445566",
        "my api key is sk-12345",
        "aadhaar 123456789012",
        "card 4111222233334444",
    ],
)
def test_is_sensitive_detects_secrets(text: str) -> None:
    assert is_sensitive(text) is True


async def test_extract_facts_falls_back_to_llm_on_none() -> None:
    rule_ext = RuleFactExtractor()
    fake_llm = FakeLLM(
        chunks=['{"facts": [{"key": "hobby", "value": "chess", "scope": "persistent", "action": "set"}]}']
    )
    llm_ext = LLMFactExtractor(fake_llm)

    facts = await extract_facts("I prefer playing chess on Sundays", rule_ext, llm_ext)
    assert len(facts) == 1
    assert facts[0] == Fact(key="hobby", value="chess", scope="persistent", action="set")


def test_vector_index_ranking_and_empty() -> None:
    empty_idx = VectorIndex([], np.empty((0, 4), dtype=np.float32))
    assert empty_idx.search([1.0, 0.0, 0.0, 0.0], k=3) == []

    matrix = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.8, 0.6, 0.0],
        ],
        dtype=np.float32,
    )
    idx = VectorIndex([10, 20, 30], matrix)
    hits = idx.search([1.0, 0.0, 0.0], k=2)
    assert [row_id for row_id, _ in hits] == [10, 30]
    assert hits[0][1] > hits[1][1]


async def test_memory_store_create_update_and_outdated_retrieval(tmp_path: Path) -> None:
    db = Database(tmp_path / "companion.db")
    store = MemoryStore(db=db, embedder=FakeEmbedder())

    res1 = await store.upsert(Fact(key="city", value="Chennai", scope="persistent"), "s1", "r1")
    assert res1["status"] == "created"
    assert res1["version"] == 1

    res_dup = await store.upsert(Fact(key="city", value="chennai", scope="persistent"), "s1", "r2")
    assert res_dup["status"] == "unchanged"
    assert res_dup["version"] == 1

    res2 = await store.upsert(Fact(key="city", value="Bangalore", scope="persistent"), "s1", "r3")
    assert res2["status"] == "updated"
    assert res2["version"] == 2
    assert res2["old_value"] == "Chennai"
    assert res2["new_value"] == "Bangalore"

    hist = store.history("city")
    assert len(hist) == 2
    assert hist[0]["version"] == 2
    assert hist[0]["is_active"] == 1
    assert hist[0]["supersedes_id"] == res1["id"]
    assert hist[1]["version"] == 1
    assert hist[1]["is_active"] == 0

    active = store.list_active()
    assert len(active) == 1
    assert active[0]["value"] == "Bangalore"

    hits_old = await store.retrieve("Chennai", k=3)
    assert all(h["value"] != "Chennai" for h in hits_old)
    hits_where = await store.retrieve("where do I live", k=3)
    assert all(h["value"] != "Chennai" for h in hits_where)
    assert any(h["value"] == "Bangalore" for h in hits_where)


async def test_temporary_and_sensitive_facts_never_written(tmp_path: Path) -> None:
    db_file = tmp_path / "companion.db"
    db = Database(db_file)
    store = MemoryStore(db=db, embedder=FakeEmbedder())

    temp_res = await store.upsert(Fact(key="state", value="tired today", scope="temporary"), "s1", "r1")
    assert temp_res == {"status": "temporary"}

    sens_res = await store.upsert(
        Fact(key="secret_note", value="my password is 123", scope="persistent"),
        "s1",
        "r2",
    )
    assert sens_res == {"status": "rejected", "reason": "sensitive"}

    assert store.list_active() == []
    with closing(sqlite3.connect(db_file)) as conn:
        count = conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
    assert count == 0


async def test_forget_deactivates_memory(tmp_path: Path) -> None:
    db = Database(tmp_path / "companion.db")
    store = MemoryStore(db=db, embedder=FakeEmbedder())

    await store.upsert(Fact(key="city", value="Bangalore", scope="persistent"), "s1", "r1")
    forget_res = await store.upsert(Fact(key="city", value="", scope="persistent", action="forget"), "s1", "r2")
    assert forget_res["status"] == "forgotten"
    assert store.list_active() == []
    assert await store.retrieve("Bangalore", k=3) == []


async def test_embedder_failure_stores_null_and_falls_back_to_keyword(tmp_path: Path) -> None:
    db_file = tmp_path / "companion.db"
    db = Database(db_file)
    store = MemoryStore(db=db, embedder=FakeEmbedder(fail=True))

    res = await store.upsert(Fact(key="city", value="Bangalore", scope="persistent"), "s1", "r1")
    assert res["status"] == "created"

    with closing(sqlite3.connect(db_file)) as conn:
        row = conn.execute("SELECT embedding FROM memories WHERE id = ?", (res["id"],)).fetchone()
    assert row[0] is None

    hits = await store.retrieve("Bangalore", k=3)
    assert len(hits) == 1
    assert hits[0]["value"] == "Bangalore"
    assert hits[0]["method"] == "keyword"


async def test_ten_concurrent_upserts_leave_consistent_chain(tmp_path: Path) -> None:
    db = Database(tmp_path / "companion.db")
    store = MemoryStore(db=db, embedder=FakeEmbedder())

    await asyncio.gather(
        *(
            store.upsert(Fact(key="city", value=f"City{i}", scope="persistent"), "s1", f"r-{i}")
            for i in range(10)
        )
    )

    active = store.list_active()
    assert len(active) == 1
    hist = store.history("city")
    assert len(hist) == 10
    versions = [row["version"] for row in hist]
    assert versions == list(range(10, 0, -1))
    for newer, older in zip(hist, hist[1:]):
        assert newer["supersedes_id"] == older["id"]


async def test_cross_session_and_user_isolation(tmp_path: Path) -> None:
    db = Database(tmp_path / "companion.db")
    store_s1 = MemoryStore(db=db, embedder=FakeEmbedder(), user_id="alice")
    await store_s1.upsert(Fact(key="name", value="Alice", scope="persistent"), "s1", "r1")

    store_s2 = MemoryStore(db=db, embedder=FakeEmbedder(), user_id="alice")
    hits = await store_s2.retrieve("name", k=3)
    assert len(hits) == 1
    assert hits[0]["value"] == "Alice"

    store_bob = MemoryStore(db=db, embedder=FakeEmbedder(), user_id="bob")
    assert store_bob.list_active() == []
    assert await store_bob.retrieve("Alice", k=3) == []


@pytest.mark.ollama
async def test_ollama_semantic_retrieval_ranks_city_first(tmp_path: Path) -> None:
    try:
        settings = get_settings()
    except ValueError as exc:
        pytest.skip(f"Settings unavailable for Ollama integration test: {exc}")

    client = OllamaClient(
        host=settings.ollama_host,
        chat_model=settings.ollama_chat_model,
        embed_model=settings.ollama_embed_model,
    )
    if not await client.is_available():
        pytest.skip(f"Ollama server is not reachable at {settings.ollama_host}.")

    db = Database(tmp_path / "ollama_mem.db")
    store = MemoryStore(db=db, embedder=client, user_id="default_user")

    await store.upsert(Fact(key="city", value="Bangalore", scope="persistent"), "s1", "r1")
    await store.upsert(Fact(key="diet", value="vegetarian", scope="persistent"), "s1", "r2")
    await store.upsert(Fact(key="favorite_color", value="blue", scope="persistent"), "s1", "r3")

    hits = await store.retrieve("Where do I stay?", k=3)
    assert hits
    assert hits[0]["key"] == "city"
    assert hits[0]["method"] == "semantic"


class _StubEmbedder:
    """Deterministic stub embedder returning caller-chosen unit vectors by substring."""

    def __init__(self, mapping: dict[str, list[float]]) -> None:
        self.mapping = mapping

    async def embed(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for text in texts:
            matched = [0.0, 0.0, 1.0]
            for needle, vec in self.mapping.items():
                if needle in text:
                    matched = vec
                    break
            out.append(matched)
        return out


async def test_semantic_relative_margin_cutoff(tmp_path: Path) -> None:
    db = Database(tmp_path / "stub_mem.db")
    # Query vector = [1.0, 0.0, 0.0]; dot products equal cosine similarities directly.
    embedder = _StubEmbedder(
        {
            "Bangalore": [0.70, float(np.sqrt(1 - 0.70**2)), 0.0],   # score 0.70
            "vegetarian": [0.50, float(np.sqrt(1 - 0.50**2)), 0.0],  # score 0.50
            "blue": [0.46, float(np.sqrt(1 - 0.46**2)), 0.0],        # score 0.46
            "strong_q": [1.0, 0.0, 0.0],
        }
    )
    store = MemoryStore(db=db, embedder=embedder)
    await store.upsert(Fact(key="city", value="Bangalore", scope="persistent"), "s1", "r1")
    await store.upsert(Fact(key="diet", value="vegetarian", scope="persistent"), "s1", "r2")
    await store.upsert(Fact(key="favorite_color", value="blue", scope="persistent"), "s1", "r3")

    # Strong top match (0.70) with margin=0.10 -> cutoff=0.60 excludes 0.50 and 0.46.
    hits = await store.retrieve("strong_q", k=3, min_score=0.43, margin=0.10)
    assert [h["key"] for h in hits] == ["city"]

    # Only-weak matches (0.50 and 0.46) -> top=0.50, cutoff=0.43 -> both survive.
    db2 = Database(tmp_path / "stub_mem2.db")
    store2 = MemoryStore(db=db2, embedder=embedder)
    await store2.upsert(Fact(key="diet", value="vegetarian", scope="persistent"), "s1", "r1")
    await store2.upsert(Fact(key="favorite_color", value="blue", scope="persistent"), "s1", "r2")
    hits2 = await store2.retrieve("strong_q", k=3, min_score=0.43, margin=0.10)
    assert [h["key"] for h in hits2] == ["diet", "favorite_color"]

    # Nothing above min_score -> returns [].
    hits3 = await store2.retrieve("strong_q", k=3, min_score=0.60, margin=0.10)
    assert hits3 == []
