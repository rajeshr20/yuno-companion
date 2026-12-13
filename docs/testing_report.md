# Testing Report

Compiled from [docs/testing_notes.md](testing_notes.md) (entries 1–26) and [docs/benchmark_results.json](benchmark_results.json).

## 1. Test Environment

- **OS:** Windows (with Application Control blocking `.venv\Scripts\pip.exe` and `conpty.node`; all commands run via `.venv\Scripts\python.exe -m ...` in an external PowerShell window; entry 5)
- **Python:** 3.14
- **Local models (Ollama):** `qwen2.5:0.5b` (chat, `OLLAMA_KEEP_ALIVE=1m`) and `nomic-embed-text` (embeddings)
- **Cloud model (Gemini):** `gemini-3.5-flash` configured in `benchmark_results.json` (free-tier quota errors reported `gemini-3.6-flash`, 20 requests/day limit; entry 24)
- **Persistence & Vector Search:** SQLite (WAL mode) + pure NumPy `VectorIndex` (cosine similarity, replacing `faiss-cpu` which failed to import on Python 3.14; entry 4)

## 2. Automated Tests

Test suites in `tests/`:
- `tests/test_database.py` — SQLite schema, migrations, sessions, messages, `next_seq`, `request_log`
- `tests/test_llm_clients.py` — streaming, chunk timeouts, retries, error classification, `max_retries`
- `tests/test_agent_manager.py` — streaming orchestration, interruption, context exclusion, error handling
- `tests/test_actions.py` — `ActionManager` versioning, idempotency, CAS execution, concurrency
- `tests/test_intent.py` — `RuleIntentParser`, filler stripping, fuzzy typos, `LLMIntentParser` fallback
- `tests/test_agent_actions.py` — end-to-end reminder lifecycle, concurrent `handle_message` & `submit`
- `tests/test_memory.py` — `RuleFactExtractor`, `LLMFactExtractor`, `VectorIndex`, `MemoryStore` + `@pytest.mark.ollama`
- `tests/test_agent_memory.py` — cross-session recall, corrections, temporary/sensitive filtering
- `tests/test_model_router.py` — complexity scoring, smalltalk, circuit breaker, trial lease, fallback
- `tests/test_agent_routing.py` — end-to-end `AgentManager` + `ModelRouter` + `PrivacyBlockedError`
- `tests/test_quota.py` — Gemini 429 quota parsing, breaker 3600s trip, parser skip, benchmark stop

Recorded test count progression from `docs/testing_notes.md` (entry 1, 19, 23):
- Phase 3a: 11 passed, then 14 passed
- Phase 3b: 21 passed
- Phase 4a: 54 passed, 1 failed, then 56 passed
- Phase 4b: 61 passed, 2 failed, then 73 passed
- Phase 5a: 118 passed, 2 failed, then 120 passed (including real-Ollama `@pytest.mark.ollama` test)
- Phase 5b: 128 passed, 2 failed (entries 16, 17)
- Phase 6a: 143 passed, 1 failed, then 145 passed (entry 19)
- Phase 6b (after second `max_retries` fix): 157 passed (entry 23)
- Phase 6c & circuit breaker hardening: **see pytest output** (pending user run; entry 26)
- Flakiness check (entry 13): 10 consecutive runs of `tests/test_agent_actions.py` all passed (7 tests each).

## 3. Demo Scenario Results (`scripts/demo_scenarios.py`)

- **Scenarios A–D (Actions & Concurrency):** Verified passing in Phase 4b (`ALL SCENARIOS PASSED`; entry 9). Scenario A confirmed v1 (18:00) `SUPERSEDED` and v2 (19:00) `EXECUTED` with `supersedes_id=1`; Scenario B confirmed 1/5 concurrent `run_due_actions()` executions; Scenario C confirmed older concurrent `submit()` interrupted/discarded and newer complete; Scenario D confirmed idempotent `create_reminder`.
- **Scenarios E–H (Memory):** Implemented for cross-session recall (E), `Chennai -> Bangalore` correction chain (F), temporary vs persistent filtering (G), and `forget where I live` (H). **NOT MEASURED** in saved output for full E–K run (pending user run).
- **Scenarios I–K (Routing, Outage, Privacy):** Implemented for 8 routing decisions (I), 3 cloud failures opening the breaker + 4th local + half-open recovery (J), and sensitive input blocked when local unavailable vs answered locally (K). **NOT MEASURED** in saved output (pending user run).

## 4. Task 5 Reliability Matrix

| Situation | Observed Behaviour | Failure Found | Improvement | Evidence |
| --- | --- | --- | --- | --- |
| Interruption (Stop / new message) | Mid-stream stop saved partial text as `interrupted`; new message superseded older concurrent reply | Test assumed `assistant_msgs[0]` was older under load | Placeholder inserted as `interrupted`, promoted only on finish + `is_latest_seq`; test matches by `request_id` | Entries 6, 11, 13 |
| Changed / typo'd instruction | `"Actually, make that 7 PM"` and `"set rahul remainder at n7pm"` initially fell through to chat | Separate regexes missed combined filler + `"make that"`; `"remainder"` had no fuzzy match | Leading filler stripping, fuzzy `difflib` + time hint, `BASE_SYSTEM_PROMPT` reminder guidance | Entries 8, 9, 10 |
| Network / provider failure | Gemini 503/404, 44.2 s single-timeout stall, and 429 daily quota exhaustion (14/15 benchmark runs failed) | 429 daily quota retried as transient; `max_retries` broke `OllamaClient`; abandoned trial could lock breaker | Two-level chunk timeouts, `LLMQuotaExhaustedError`, 3600s trip + local fallback, trial lease & `release_trial` | Entries 2, 3, 21, 23, 24, 26 |
| Outdated / conflicting memory | Corrections supersede old version (`is_active=0`); `forget` deactivates slot | Query `"Where do I live?"` after forget still matched `diet`/`name` above 0.43 floor | `min_score=0.43` + `margin=0.10` relative cutoff; accepted recall trade-off | Entries 15, 18, 14 |
| Sensitive input | `"my password is hunter2"` routed locally, blocked from cloud | `RuleFactExtractor` returned `None`, giving no user feedback and risking cloud LLM extractor call | Pre-extraction `is_sensitive()` check + `"rejected"` event; `PrivacyBlockedError` if local is down | Entries 16, 22 |
| Simultaneous requests across sessions | Concurrent `handle_message` / `submit` tested within one session | Multi-session concurrent live run not yet tested | Per-session `next_seq` and `_inflight` task map | Entry 14 |
| Hallucinated action confirmation | `"make the remainder at 6"` -> `"gym"` -> `"change the time into 4pm"` (no active reminder) caused LLM to fabricate `"I've set..."` / `"Done! I've updated..."` with no action row | Clarification had no pending state, guard only ran on reminder-keyword inputs, and reschedule with no active reminder fell through to LLM | Per-session pending clarification (5-min TTL), deterministic no-active-reminder reply, universal post-stream `hallucinated_action_claim_blocked` DB overwrite, and strengthened prompt | Entry 27 |

## 5. Failures Found and Fixed (Chronological)

1. **Windows Application Control blocked executables (Entry 5):** `pip.exe` and `conpty.node` were blocked; switched all invocations to `python -m ...` in an external PowerShell window.
2. **FAISS import failure on Python 3.14 (Entry 4):** `faiss-cpu` raised `ImportError`; replaced with pure NumPy cosine similarity in `VectorIndex`.
3. **Gemini 503/404 handling (Entry 2):** Separated `LLMTransientError` (429/500/503/timeouts) from `LLMPermanentError` (400/401/403/404) and restricted retries to pre-first-chunk transient errors.
4. **44.2 s timeout stall (Entry 3):** Replaced single overall timeout with first-chunk (12 s, later 8 s for router) and idle (15 s) timeouts.
5. **Streamlit duplicate-chunk display bug (Entry 7):** End of streamed response rendered twice; fixed by rerunning and redrawing from SQLite after `"done"`.
6. **Intent parser misses (Entries 8, 9, 10):** Added active-reminder ambiguity fallback (`"push it to after dinner around 8"`), leading filler stripping (`"Actually, make that 7 PM"`), and fuzzy keyword + time-hint matching (`"set rahul remainder at n7pm"`).
7. **Privacy gap before fact extraction (Entry 16):** `"my password is hunter2"` returned `None` from `RuleFactExtractor` without yielding feedback; added pre-extraction `is_sensitive()` check in `AgentManager`.
8. **`max_retries` `AttributeError` (Entry 23):** Shared `stream_with_retry(..., max_retries=self.max_retries)` edit broke `OllamaClient` and `FakeLLM`; added `max_retries=2` to both and `**kwargs` forwarding in test monkeypatches.
9. **Gemini free-tier 429 daily quota (Entry 24):** Retries burned the 20 req/day quota; added `LLMQuotaExhaustedError`, zero-retry benchmark cloud runs, 3600s breaker trip, local fallback, and parser skipping.
10. **Circuit breaker review gaps (Entry 26):** Fixed abandoned half-open trials locking out cloud (added 60 s `trial_timeout_s` lease + `release_trial()`) and late failures shortening a 1-hour quota trip (added `max()`).
11. **Hallucinated reminder confirmation (Entry 27):** Local `qwen2.5:0.5b` fabricated a confirmation for `"make the remainder at 6"`; fixed in rule parsing + `AgentManager` action-claim guard.

## 6. Known Limitations

- **At-most-once action execution (Entry 11):** Actions are marked `EXECUTED` before side effects; real external side effects would require an `EXECUTING` state and provider idempotency keys.
- **Memory thresholds tuned on small sample (Entry 15):** `min_score=0.43` and `margin=0.10` were calibrated on 6 memories and 8 queries.
- **Routing evaluation partially tuned on held-out cases (Entry 20):** `"see you later"`, `"ok thanks"`, and `"okay thanks"` were added to `_SMALLTALK_PHRASES` after viewing the 12 held-out cases, so the AFTER score is not independent.
- **Small 0.5B local model quality & cold start (Entry 25):** `qwen2.5:0.5b` is less accurate than Gemini and incurs a 2615.5 ms first-token cold start after the 1-minute Ollama keep-alive expires (warm first-token: 29.6–47.1 ms).
- **Cloud benchmark limited by free-tier quota (Entries 24, 25):** Only 1 of 15 cloud runs succeeded in `docs/benchmark_results.json` (4190.93 ms first token, 4192.09 ms total); the remaining 14 failed with 429 `RESOURCE_EXHAUSTED`.
- **Plaintext sensitive history (Entries 16, 22):** Raw sensitive messages are blocked from cloud LLMs but still stored in plaintext in the SQLite `messages` table.

## 7. Items Marked `NOT MEASURED`

- **Complete cloud latency benchmark:** **NOT MEASURED** (14/15 failed with 429 in `docs/benchmark_results.json`; only 1 run succeeded plus 3 earlier partial runs in entry 25).
- **Live network connectivity loss during a request:** **NOT MEASURED** (entry 14).
- **Multiple simultaneous requests across different sessions:** **NOT MEASURED** (entry 14).
- **Final post-Phase-6c / post-hardening `pytest` count:** **NOT MEASURED** (pending user run; entry 26).
- **`evaluate_router.py` BEFORE (`--exclude-phrases`) and AFTER run outputs:** **NOT MEASURED** (pending user run; entry 20).
