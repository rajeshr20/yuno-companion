"""Long-term memory extraction, embedding, vector indexing, and versioned SQLite storage."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator, Sequence
from contextlib import closing, contextmanager
from datetime import datetime, timezone
import hashlib
import json
import logging
import re
import sqlite3
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np
from pydantic import BaseModel, Field, ValidationError, field_validator

from companion.database import Database
from companion.llm_clients import LLMClient, LLMTransientError

logger = logging.getLogger(__name__)

_FAKE_EMBED_DIMS = 256
_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "do",
        "does",
        "for",
        "from",
        "i",
        "in",
        "is",
        "it",
        "me",
        "my",
        "of",
        "on",
        "or",
        "search_document",
        "search_query",
        "that",
        "the",
        "to",
        "user",
        "was",
        "what",
        "where",
        "who",
        "with",
    }
)

_SENSITIVE_RE = re.compile(
    r"(?:\b(?:password|passcode|otp|pin|api[\s_-]?key|secret|credit\s+card|debit\s+card|"
    r"cvv|aadhaar|pan\s+number|ssn)\b|\d{12,})",
    re.IGNORECASE,
)

_QUESTION_START_RE = re.compile(
    r"^(?:what|where|who|when|how|do|does|can|could|is|are)(?:\b|['’])",
    re.IGNORECASE,
)

_FILLER_PREFIX_RE = re.compile(
    r"^(?:actually|no|wait|sorry|okay|ok|hey|um|oh|hmm|please|i\s+meant|i\s+mean)"
    r"(?:,\s*|\s+)",
    re.IGNORECASE,
)

_TEMPORARY_RE = re.compile(
    r"\b(?:today|tonight|right\s+now|at\s+the\s+moment|currently|this\s+week|"
    r"tired|hungry|busy|sleepy|bored|in\s+a\s+hurry|stressed)\b",
    re.IGNORECASE,
)

_FORGET_RE = re.compile(
    r"^(?:forget|delete|remove)\s+(?:my\s+)?(.+?)(?:\s+from\s+memory)?[.!]*$",
    re.IGNORECASE,
)
_NAME_RE = re.compile(
    r"^(?:my\s+name\s+is|call\s+me|i\s+(?:am|'m)\s+called)\s+(.+?)[.!]*$",
    re.IGNORECASE,
)
_MOVED_FROM_TO_RE = re.compile(
    r"^i\s+(?:have\s+)?moved\s+from\s+.+?\s+to\s+(.+?)[.!]*$",
    re.IGNORECASE,
)
_CITY_RE = re.compile(
    r"^(?:i\s+(?:live|stay)\s+in|i\s+(?:am|'m)\s+based\s+in|i\s+(?:have\s+)?moved\s+to)\s+(.+?)[.!]*$",
    re.IGNORECASE,
)
_DIET_RE = re.compile(
    r"^i\s*(?:'m|am)\s+(vegetarian|vegan|non-vegetarian|eggetarian)\b[.!]*$",
    re.IGNORECASE,
)
_WORKPLACE_RE = re.compile(
    r"^i\s+work\s+(?:at|for)\s+(.+?)[.!]*$",
    re.IGNORECASE,
)
_JOB_TITLE_RE = re.compile(
    r"^i\s+work\s+as\s+(?:an?\s+)?(.+?)[.!]*$",
    re.IGNORECASE,
)
_FAVORITE_RE = re.compile(
    r"^my\s+favou?rite\s+([a-zA-Z0-9_\s-]+?)\s+is\s+(.+?)[.!]*$",
    re.IGNORECASE,
)
_RELATION_NAME_RE = re.compile(
    r"^my\s+(sister|brother|mother|father|wife|husband|friend|dog|cat)'s\s+name\s+is\s+(.+?)[.!]*$",
    re.IGNORECASE,
)
_FIRST_PERSON_CUE_RE = re.compile(
    r"\b(?:my|i'm|i\s+am|i\s+live|i\s+work|i\s+prefer)\b",
    re.IGNORECASE,
)

_FORGET_ALIASES: dict[str, str] = {
    "where i live": "city",
    "city": "city",
    "location": "city",
    "hometown": "city",
    "name": "name",
    "diet": "diet",
    "workplace": "workplace",
    "company": "workplace",
    "employer": "workplace",
    "job": "job_title",
    "job title": "job_title",
    "role": "job_title",
    "profession": "job_title",
}


def _utc_now() -> str:
    """Return the current UTC timestamp as an ISO 8601 string."""
    return datetime.now(timezone.utc).isoformat()


def _to_snake_case(raw: str, max_len: int = 40) -> str:
    """Normalize a slot label to snake_case truncated to `max_len` characters."""
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", raw.strip().lower()).strip("_")
    return cleaned[:max_len].strip("_")


def _stem_token(token: str) -> str:
    """Apply crude suffix stemming ('s', 'ing', 'ed') for keyword/fake embedding."""
    if len(token) > 4 and token.endswith("ing"):
        return token[:-3]
    if len(token) > 3 and token.endswith("ed"):
        return token[:-2]
    if len(token) > 3 and token.endswith("s"):
        return token[:-1]
    return token


def _tokenize_and_stem(text: str) -> list[str]:
    """Lowercase, extract alphanumeric words, filter stopwords, and stem tokens."""
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    stemmed: list[str] = []
    for tok in tokens:
        if tok in _STOPWORDS:
            continue
        stem = _stem_token(tok)
        if stem and stem not in _STOPWORDS:
            stemmed.append(stem)
    return stemmed


def _clean_extracted_value(raw: str) -> str:
    """Strip trailing correction clauses (e.g. ', not Rakesh') and punctuation."""
    cleaned = re.sub(r",?\s+not\s+.+$", "", raw.strip(), flags=re.IGNORECASE)
    return cleaned.strip(" .,!")


def _strip_leading_fillers(text: str) -> str:
    """Repeatedly strip leading conversational fillers while keeping a non-empty remainder."""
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


@runtime_checkable
class Embedder(Protocol):
    """Protocol implemented by async text embedding providers."""

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Return one embedding vector per input string."""
        ...


class FakeEmbedder:
    """Deterministic 256-dim bag-of-words hashed embedder for offline unit tests."""

    def __init__(self, fail: bool = False, dims: int = _FAKE_EMBED_DIMS) -> None:
        """Configure optional failure injection and vector dimensionality."""
        self.fail = fail
        self.dims = dims
        self.calls = 0

    def _embed_one(self, text: str) -> list[float]:
        """Hash stemmed tokens into a fixed-width L2-normalised float vector."""
        vec = np.zeros(self.dims, dtype=np.float32)
        for token in _tokenize_and_stem(text):
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dims
            vec[idx] += 1.0
        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            vec /= norm
        return vec.tolist()

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Return deterministic embeddings, or raise LLMTransientError when `fail=True`."""
        self.calls += 1
        if self.fail:
            raise LLMTransientError("Simulated embedder failure.")
        return [self._embed_one(text) for text in texts]


class Fact(BaseModel):
    """Structured memory slot extracted from a user message."""

    key: str = Field(max_length=40)
    value: str = Field(default="", max_length=200)
    scope: Literal["persistent", "temporary"] = "persistent"
    action: Literal["set", "forget"] = "set"

    @field_validator("key")
    @classmethod
    def _validate_snake_case_key(cls, value: str) -> str:
        """Ensure `key` is non-empty snake_case within 40 characters."""
        snake = _to_snake_case(value, max_len=40)
        if not snake:
            raise ValueError("Fact key must be non-empty snake_case.")
        return snake


def is_sensitive(text: str) -> bool:
    """Return True if `text` appears to contain credentials, IDs, or 12+ digit runs."""
    if not isinstance(text, str):
        return False
    return bool(_SENSITIVE_RE.search(text))


class RuleFactExtractor:
    """Deterministic regex-based extractor for personal facts, corrections, and forget requests."""

    def extract(self, text: str) -> list[Fact] | None:
        """Extract facts, return `[]` if nothing to remember, or `None` if ambiguous."""
        if not isinstance(text, str) or not text.strip():
            return []

        raw = text.strip()
        if raw.endswith("?") or _QUESTION_START_RE.match(raw):
            return []

        cleaned = _strip_leading_fillers(raw)
        if cleaned.endswith("?") or _QUESTION_START_RE.match(cleaned):
            return []

        forget_match = _FORGET_RE.match(cleaned)
        if forget_match:
            target_phrase = forget_match.group(1).strip().lower()
            key = _FORGET_ALIASES.get(target_phrase)
            if key is None:
                fav_forget = re.match(r"^favou?rite\s+(.+)$", target_phrase, re.IGNORECASE)
                if fav_forget:
                    key = f"favorite_{_to_snake_case(fav_forget.group(1), max_len=31)}"
                else:
                    rel_forget = re.match(
                        r"^(sister|brother|mother|father|wife|husband|friend|dog|cat)'s\s+name$",
                        target_phrase,
                        re.IGNORECASE,
                    )
                    if rel_forget:
                        key = f"{rel_forget.group(1).lower()}_name"
                    else:
                        key = _to_snake_case(target_phrase)
            if key:
                return [Fact(key=key, value="", scope="persistent", action="forget")]
            return []

        if _TEMPORARY_RE.search(cleaned):
            return [Fact(key="state", value=cleaned[:200], scope="temporary", action="set")]

        name_match = _NAME_RE.match(cleaned)
        if name_match:
            val = _clean_extracted_value(name_match.group(1))
            if val:
                return [Fact(key="name", value=val[:200], scope="persistent")]

        moved_from_to = _MOVED_FROM_TO_RE.match(cleaned)
        if moved_from_to:
            val = _clean_extracted_value(moved_from_to.group(1))
            if val:
                return [Fact(key="city", value=val[:200], scope="persistent")]

        city_match = _CITY_RE.match(cleaned)
        if city_match:
            val = _clean_extracted_value(city_match.group(1))
            if val:
                return [Fact(key="city", value=val[:200], scope="persistent")]

        diet_match = _DIET_RE.match(cleaned)
        if diet_match:
            val = diet_match.group(1).strip().lower()
            return [Fact(key="diet", value=val, scope="persistent")]

        workplace_match = _WORKPLACE_RE.match(cleaned)
        if workplace_match:
            val = _clean_extracted_value(workplace_match.group(1))
            if val:
                return [Fact(key="workplace", value=val[:200], scope="persistent")]

        job_match = _JOB_TITLE_RE.match(cleaned)
        if job_match:
            val = _clean_extracted_value(job_match.group(1))
            if val:
                return [Fact(key="job_title", value=val[:200], scope="persistent")]

        fav_match = _FAVORITE_RE.match(cleaned)
        if fav_match:
            slot = _to_snake_case(fav_match.group(1), max_len=31)
            val = _clean_extracted_value(fav_match.group(2))
            if slot and val:
                return [Fact(key=f"favorite_{slot}", value=val[:200], scope="persistent")]

        rel_match = _RELATION_NAME_RE.match(cleaned)
        if rel_match:
            relation = rel_match.group(1).lower()
            val = _clean_extracted_value(rel_match.group(2))
            if val:
                return [Fact(key=f"{relation}_name", value=val[:200], scope="persistent")]

        if _FIRST_PERSON_CUE_RE.search(cleaned):
            return None

        return []


class LLMFactExtractor:
    """LLM-backed fallback fact extractor returning Pydantic-validated `Fact` objects."""

    def __init__(self, llm: LLMClient) -> None:
        """Initialize the extractor with an async LLMClient."""
        self.llm = llm

    async def extract(self, text: str) -> list[Fact]:
        """Extract facts as strict JSON from `text`, returning `[]` on any error."""
        system = (
            "Extract personal facts about the user from their message. "
            "Return ONLY a JSON object (no markdown, no prose) matching:\n"
            '{"facts": [{"key": string, "value": string, '
            '"scope": "persistent"|"temporary", "action": "set"|"forget"}]}\n'
            "Rules:\n"
            "- Use short snake_case slot keys (max 40 chars), e.g. name, city, diet, hobby.\n"
            "- Mark momentary states (tired, hungry, busy, today, currently) as scope 'temporary'.\n"
            "- If there are no personal facts, return {\"facts\": []}."
        )
        try:
            raw = await self.llm.generate([{"role": "user", "content": text}], system=system)
            cleaned = raw.strip()
            if cleaned.startswith("```"):
                cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE).strip()
            payload = json.loads(cleaned)
            raw_facts = payload.get("facts", []) if isinstance(payload, dict) else []
            return [Fact.model_validate(item) for item in raw_facts]
        except asyncio.CancelledError:
            raise
        except (Exception, ValidationError) as exc:
            logger.warning("LLMFactExtractor failed, returning empty facts: %s", exc)
            return []


async def extract_facts(
    text: str,
    rule_extractor: RuleFactExtractor,
    llm_extractor: LLMFactExtractor | None = None,
) -> list[Fact]:
    """Extract facts using deterministic rules first, calling `llm_extractor` only on `None`."""
    rule_result = rule_extractor.extract(text)
    if rule_result is not None:
        return rule_result
    if llm_extractor is not None:
        return await llm_extractor.extract(text)
    return []


def fact_to_sentence(key: str, value: str) -> str:
    """Render a `(key, value)` memory slot as a natural-language sentence for embedding."""
    if key == "name":
        return f"The user's name is {value}"
    if key == "city":
        return f"The user lives in {value}"
    if key == "diet":
        return f"The user is {value}"
    if key == "workplace":
        return f"The user works at {value}"
    if key == "job_title":
        return f"The user works as {value}"
    return f"The user's {key.replace('_', ' ')} is {value}"


class VectorIndex:
    """Pure NumPy cosine-similarity index over L2-normalised float32 vectors."""

    def __init__(self, ids: Sequence[int], matrix: np.ndarray) -> None:
        """Build a normalised matrix index aligned with `ids`."""
        self.ids = [int(i) for i in ids]
        if len(self.ids) == 0 or matrix.size == 0:
            self._matrix = np.empty((0, 0), dtype=np.float32)
            return

        arr = np.asarray(matrix, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms = np.where(norms == 0.0, 1.0, norms)
        self._matrix = arr / norms

    def search(self, query_vec: Sequence[float] | np.ndarray, k: int) -> list[tuple[int, float]]:
        """Return up to `k` `(id, cosine_score)` pairs sorted from highest to lowest."""
        if len(self.ids) == 0 or k <= 0 or self._matrix.size == 0:
            return []

        query = np.asarray(query_vec, dtype=np.float32).reshape(-1)
        q_norm = float(np.linalg.norm(query))
        if q_norm == 0.0:
            return [(row_id, 0.0) for row_id in self.ids[:k]]
        query = query / q_norm

        scores = self._matrix @ query
        top_indices = np.argsort(-scores)[:k]
        return [(self.ids[int(idx)], float(scores[int(idx)])) for idx in top_indices]


def _keyword_overlap_score(query: str, sentence: str) -> float:
    """Compute stemmed token overlap ratio between `query` and a memory sentence."""
    q_tokens = set(_tokenize_and_stem(query))
    s_tokens = set(_tokenize_and_stem(sentence))
    if not q_tokens or not s_tokens:
        return 0.0
    shared = q_tokens & s_tokens
    return len(shared) / len(q_tokens)


class MemoryStore:
    """Versioned SQLite memory store with semantic vector search and keyword fallback."""

    DOC_PREFIX = "search_document: "
    QUERY_PREFIX = "search_query: "

    def __init__(
        self,
        db: Database,
        embedder: Embedder | None,
        user_id: str = "default_user",
    ) -> None:
        """Initialize MemoryStore for a specific `user_id`."""
        self.db = db
        self.embedder = embedder
        self.user_id = user_id

    @contextmanager
    def _write_tx(self) -> Iterator[sqlite3.Connection]:
        """Open a SQLite connection inside a `BEGIN IMMEDIATE` write transaction."""
        conn = self.db._connect()
        conn.isolation_level = None
        try:
            conn.execute("BEGIN IMMEDIATE")
            yield conn
            conn.execute("COMMIT")
        except BaseException:
            try:
                conn.execute("ROLLBACK")
            except sqlite3.Error:
                pass
            raise
        finally:
            conn.close()

    async def _embed_document(self, key: str, value: str) -> bytes | None:
        """Embed `fact_to_sentence(key, value)` as float32 bytes, returning None on failure."""
        if self.embedder is None:
            return None
        sentence = f"{self.DOC_PREFIX}{fact_to_sentence(key, value)}"
        try:
            vectors = await self.embedder.embed([sentence])
            if not vectors:
                logger.warning("Embedder returned empty list for key=%s; storing NULL embedding.", key)
                return None
            return np.asarray(vectors[0], dtype=np.float32).tobytes()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("Embedding failed for key=%s (%s); storing NULL embedding.", key, exc)
            return None

    async def upsert(self, fact: Fact, session_id: str, request_id: str) -> dict[str, Any]:
        """Store, update, or forget a fact atomically with version tracking."""
        if is_sensitive(fact.key) or is_sensitive(fact.value):
            logger.info("Rejected sensitive fact for user=%s key=%s", self.user_id, fact.key)
            return {"status": "rejected", "reason": "sensitive"}

        if fact.scope == "temporary":
            logger.info("Skipped temporary fact for user=%s key=%s", self.user_id, fact.key)
            return {"status": "temporary"}

        now_iso = _utc_now()

        if fact.action == "forget":
            with self._write_tx() as conn:
                existing = conn.execute(
                    """
                    SELECT id, version FROM memories
                    WHERE user_id = ? AND mem_key = ? AND is_active = 1
                    LIMIT 1
                    """,
                    (self.user_id, fact.key),
                ).fetchone()
                if existing is None:
                    return {"status": "not_found", "key": fact.key}

                conn.execute(
                    "UPDATE memories SET is_active = 0, updated_at = ? WHERE id = ? AND is_active = 1",
                    (now_iso, int(existing["id"])),
                )
            logger.info(
                "Forgot memory id=%d user=%s key=%s",
                int(existing["id"]),
                self.user_id,
                fact.key,
            )
            return {"status": "forgotten", "id": int(existing["id"]), "key": fact.key}

        embedding_blob = await self._embed_document(fact.key, fact.value)

        with self._write_tx() as conn:
            existing = conn.execute(
                """
                SELECT * FROM memories
                WHERE user_id = ? AND mem_key = ? AND is_active = 1
                LIMIT 1
                """,
                (self.user_id, fact.key),
            ).fetchone()

            if existing is None:
                cursor = conn.execute(
                    """
                    INSERT INTO memories (
                        user_id, mem_key, value, scope, version, is_active, embedding,
                        created_at, updated_at, supersedes_id, source_session, source_request_id
                    ) VALUES (?, ?, ?, ?, 1, 1, ?, ?, ?, NULL, ?, ?)
                    """,
                    (
                        self.user_id,
                        fact.key,
                        fact.value,
                        fact.scope,
                        embedding_blob,
                        now_iso,
                        now_iso,
                        session_id,
                        request_id,
                    ),
                )
                new_id = int(cursor.lastrowid)
                logger.info(
                    "Created memory id=%d user=%s key=%s version=1",
                    new_id,
                    self.user_id,
                    fact.key,
                )
                return {"status": "created", "id": new_id, "key": fact.key, "version": 1}

            old_id = int(existing["id"])
            old_value = str(existing["value"])
            if old_value.strip().lower() == fact.value.strip().lower():
                logger.info(
                    "Unchanged memory id=%d user=%s key=%s version=%d",
                    old_id,
                    self.user_id,
                    fact.key,
                    int(existing["version"]),
                )
                return {
                    "status": "unchanged",
                    "id": old_id,
                    "key": fact.key,
                    "version": int(existing["version"]),
                }

            cur = conn.execute(
                "UPDATE memories SET is_active = 0, updated_at = ? WHERE id = ? AND is_active = 1",
                (now_iso, old_id),
            )
            if cur.rowcount == 0:
                raise RuntimeError(f"Concurrent modification on memory id={old_id}")

            new_version = int(existing["version"]) + 1
            cursor = conn.execute(
                """
                INSERT INTO memories (
                    user_id, mem_key, value, scope, version, is_active, embedding,
                    created_at, updated_at, supersedes_id, source_session, source_request_id
                ) VALUES (?, ?, ?, ?, ?, 1, ?, ?, ?, ?, ?, ?)
                """,
                (
                    self.user_id,
                    fact.key,
                    fact.value,
                    fact.scope,
                    new_version,
                    embedding_blob,
                    now_iso,
                    now_iso,
                    old_id,
                    session_id,
                    request_id,
                ),
            )
            new_id = int(cursor.lastrowid)

        logger.info(
            "Updated memory id=%d supersedes_id=%d user=%s key=%s version=%d",
            new_id,
            old_id,
            self.user_id,
            fact.key,
            new_version,
        )
        return {
            "status": "updated",
            "id": new_id,
            "key": fact.key,
            "version": new_version,
            "old_value": old_value,
            "new_value": fact.value,
        }

    async def retrieve(
        self,
        query: str,
        k: int = 3,
        min_score: float = 0.0,
        margin: float = 0.10,
    ) -> list[dict[str, Any]]:
        """Retrieve up to `k` active persistent memories ranked by semantic or keyword score."""
        if k <= 0 or not isinstance(query, str) or not query.strip():
            return []

        with closing(self.db._connect()) as conn:
            rows = conn.execute(
                """
                SELECT id, mem_key, value, embedding
                FROM memories
                WHERE user_id = ? AND is_active = 1 AND scope = 'persistent'
                ORDER BY id ASC
                """,
                (self.user_id,),
            ).fetchall()

        if not rows:
            return []

        query_vec: list[float] | None = None
        if self.embedder is not None:
            try:
                vecs = await self.embedder.embed([f"{self.QUERY_PREFIX}{query}"])
                if vecs:
                    query_vec = vecs[0]
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("Query embedding failed (%s); falling back to keyword search.", exc)

        semantic_items: list[dict[str, Any]] = []
        keyword_items: list[dict[str, Any]] = []
        semantic_rows: list[sqlite3.Row] = []
        keyword_rows: list[sqlite3.Row] = []

        for row in rows:
            if query_vec is not None and row["embedding"] is not None:
                semantic_rows.append(row)
            else:
                keyword_rows.append(row)

        if semantic_rows and query_vec is not None:
            row_by_id = {int(r["id"]): r for r in semantic_rows}
            vectors = [np.frombuffer(r["embedding"], dtype=np.float32) for r in semantic_rows]
            matrix = np.vstack(vectors)
            index = VectorIndex(list(row_by_id.keys()), matrix)
            for row_id, score in index.search(query_vec, len(semantic_rows)):
                row = row_by_id[row_id]
                semantic_items.append(
                    {
                        "key": str(row["mem_key"]),
                        "value": str(row["value"]),
                        "score": float(score),
                        "method": "semantic",
                    }
                )

        if semantic_items:
            semantic_items.sort(key=lambda item: item["score"], reverse=True)
            cutoff = max(min_score, semantic_items[0]["score"] - margin)
            semantic_items = [item for item in semantic_items if item["score"] >= cutoff]

        for row in keyword_rows:
            sentence = fact_to_sentence(str(row["mem_key"]), str(row["value"]))
            score = _keyword_overlap_score(query, sentence)
            if score > 0.0:
                keyword_items.append(
                    {
                        "key": str(row["mem_key"]),
                        "value": str(row["value"]),
                        "score": float(score),
                        "method": "keyword",
                    }
                )

        combined = semantic_items + keyword_items
        combined.sort(key=lambda item: item["score"], reverse=True)
        return combined[:k]

    def list_active(self) -> list[dict[str, Any]]:
        """Return all active persistent memories for `self.user_id`."""
        with closing(self.db._connect()) as conn:
            rows = conn.execute(
                """
                SELECT id, user_id, mem_key, value, scope, version, is_active,
                       created_at, updated_at, supersedes_id, source_session, source_request_id
                FROM memories
                WHERE user_id = ? AND is_active = 1
                ORDER BY id ASC
                """,
                (self.user_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def history(self, key: str) -> list[dict[str, Any]]:
        """Return all versions for `(self.user_id, key)` ordered newest first."""
        with closing(self.db._connect()) as conn:
            rows = conn.execute(
                """
                SELECT id, user_id, mem_key, value, scope, version, is_active,
                       created_at, updated_at, supersedes_id, source_session, source_request_id
                FROM memories
                WHERE user_id = ? AND mem_key = ?
                ORDER BY version DESC, id DESC
                """,
                (self.user_id, key),
            ).fetchall()
        return [dict(row) for row in rows]
