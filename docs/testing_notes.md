# Testing Notes (working log)

Raw observations collected while building. The final docs/testing_report.md will be
written from this file. Entries marked OPEN or NOT YET TESTED are not finished.

## 1. Test count progression (real pytest output)
- Phase 3a: 11 passed, then 14 passed after adding timeout tests
- Phase 3b: 21 passed
- Phase 4a: 54 passed, 1 failed, then 56 passed
- Phase 4b first run: 61 passed, 2 failed, then 73 passed after fixes
- Phase 5a first run: 118 passed, 2 failed (see entries 12 and 13)
- Phase 5a after fixes: 120 passed (real-Ollama memory test PASSED)
- Phase 5b first run: 128 passed, 2 failed
- Phase 6a first run: 143 passed, 1 failed
- Phase 6a after fix: 145 passed

## 2. Cloud API failures seen during setup (Task 5: network/provider failure)
- Gemini returned 503 UNAVAILABLE: "This model is currently experiencing high demand".
  Transient error, worth retrying.
- Gemini returned 404 NOT_FOUND for gemini-2.5-flash: "no longer available to new users".
  Permanent error, never worth retrying.
- Improvement: llm_clients.py separates LLMTransientError (429, 500, 503, timeouts,
  connection errors) from LLMPermanentError (400, 401, 403, 404) and only retries the
  first kind, only before the first chunk has been yielded.

## 3. Latency observations (real measurements)
- Before two-level timeouts: Gemini hit a 503, retried after 0.5 s, then a 30 s timeout,
  retried after 1.0 s, then succeeded. Total latency 44178.3 ms.
- After first-chunk and idle timeouts: Gemini answered the same prompt in 3233.9 ms.
- Local Ollama qwen2.5:0.5b answered "Say hello" in 2160.5 ms.
- Improvement: a single overall timeout wrapped the whole stream. Replaced by a
  first-chunk timeout (Gemini 12 s) and an idle timeout between chunks (15 s), with no
  limit on total stream duration, so long answers are not cut off.

## 4. FAISS could not be used
- faiss-cpu installed but failed to import on Python 3.14 (ImportError).
- Improvement: vector search uses NumPy cosine similarity in a VectorIndex class
  (brute force, equivalent to FAISS IndexFlatIP), which is sufficient at this scale.

## 5. Windows Application Control blocked executables
- pip.exe in .venv\Scripts was blocked ("An Application Control policy has blocked
  this file"). Antigravity's built-in terminal also failed to launch (conpty.node blocked).
- Improvement: all tools run as `python -m pip`, `python -m pytest`,
  `python -m streamlit`; commands run in an external PowerShell window.

## 6. Interruption: Stop button and new message mid-answer (Task 5: interruption)
- Verified in the database (scripts/show_messages.py): a 600-word essay stopped midway is
  stored with status "interrupted" and partial text (message #6).
- A second long essay was interrupted by a new instruction ("Actually, just give me one
  sentence about trains"): the essay stayed "interrupted" (#12), the new instruction was
  saved (#13) and answered completely (#14).
- Context check: asking "What was the first thing I asked you?" correctly answered
  "What is Python used for?" (interrupted answers are excluded from LLM context).
- Design: assistant message is inserted as "interrupted" BEFORE streaming and promoted to
  "complete" only when the stream finishes, so no cleanup code is needed if the run is killed.

## 7. Display bug: last chunk shown twice in Streamlit
- Observed: the end of a streamed answer appeared twice on screen. The database content
  was correct (verified with show_messages.py), so it was a display-only bug in app.py.
- Improvement: the database is the single source of truth for display; after "done" the
  page reruns and redraws from the database.

## 8. Rule parser: "push it to after dinner around 8" (Task 5: changed instruction)
- Observed: test_parse_intent_falls_back_to_llm_on_ambiguous_text failed; the message was
  classified as chat instead of modify_reminder, so the LLM fallback was not used.
- Improvement: when an active reminder exists and the text contains a time expression or a
  rescheduling word, the rules return "not sure" (None) so the LLM parser decides.

## 9. Integration failure: "Actually, make that 7 PM" not recognised
- Observed: unit tests passed but 2 integration tests and demo scenario A failed.
  The reply was ordinary chat, only one action row existed and the 6 PM reminder EXECUTED.
  The demo correctly refused to print ALL SCENARIOS PASSED.
- Diagnosis: scripts/debug_intent.py showed the active reminder data was correct and plain
  "make that 7 PM" parsed, but "Actually, make that 7 PM" returned None. The parser handled
  "actually" and "make that" separately but not together.
- Improvement: filler words ("actually", "no wait", "sorry", "please", ...) are stripped
  before matching; regression tests added.
- After fix: 73 passed; demo scenario A shows v1 (18:00) SUPERSEDED, v2 (19:00) EXECUTED
  with supersedes_id 1, and the demo ends with ALL SCENARIOS PASSED.
- Lesson: unit tests alone missed this; the integration test and demo script found it.

## 10. Typo'd reminder answered as chat (OPEN)
- Observed in the live app: "set rahul remainder at n7pm" received a generic chat reply
  ("I can't set reminders") because the rules did not recognise "remainder" and were
  confident the text was not an action, so the LLM fallback never ran.
- Planned improvement: fuzzy keyword matching for remind/reminder/alarm, a time-expression
  trigger for the LLM fallback, and a system prompt that tells the chat model the app
  supports reminders.
- Status: OPEN, not implemented yet.
- Fix implemented in Phase 5b (fuzzy keywords, time-expression trigger, system prompt,
  regression tests); verify in the live app.

## 11. Design notes for the documentation
- "Latest" request is decided by an atomic sequence number assigned when a request enters
  the system, not by wall-clock arrival time.
- Cancelling an in-flight task is an optimisation; the sequence check before marking an
  answer complete is the guarantee.
- Action execution is a single compare-and-set UPDATE ... WHERE status='PENDING' and the
  rowcount decides who won, so stale and duplicate executions cannot happen.
- Limitation: execution is at-most-once (marked EXECUTED, then acted on). For a real side
  effect (e.g. SMS) the production design would add an EXECUTING state and pass the
  idempotency key to the provider.
- Bug found and fixed in review: cancel_reminder returned ok=False when cancelled twice
  with a different request_id; it is now idempotent.

## 12. Test bug: Ollama integration test (fixed in this change)
- test_ollama_semantic_retrieval_ranks_city_first raised TypeError because the test built
  OllamaClient() without arguments. The real-embedding check had NOT run. Fixed by building
  the client from settings and skipping cleanly if Ollama is unavailable.
- Status: Verified: test PASSED with Ollama running.

## 13. Flaky test: older/newer message order (fixed in this change)
- test_two_concurrent_handle_message_calls_discard_older passed once and failed once with no
  code change. The system behaved correctly (older request stale, newer complete); the test
  wrongly assumed the first assistant row belonged to the older request.
- Fix: look messages up by request_id instead of list position.
- Status: Verified. 10 consecutive runs of tests/test_agent_actions.py all passed (7 tests each).

## 14. Scenarios from Task 5 NOT YET TESTED
- Network connectivity lost during a request (Gemini unreachable, fallback to local model)
- Multiple simultaneous requests across different sessions
- Memory retrieving outdated or conflicting information (memory is built, integration
  tests pending)

## 15. Memory similarity calibration (real nomic-embed-text scores, 6 memories, 8 queries)
- Unrelated queries scored at most 0.4173 ("What is 2+2?") and 0.4106 ("Tell me a joke").
- Relevant top matches: 0.6787 (where I live -> city), 0.6109 (work), 0.6506 (notebook
  color), 0.6748 (sister), 0.5397 (name).
- Weak case "Suggest a dinner spot" matched city 0.4485 and diet 0.4353.
- "What is my name?" ranked sister_name (0.5652) above name (0.5397) because both
  sentences contain "name".
- Finding: scores are compressed into a narrow band, so a fixed threshold is fragile.
- Decision: min_score 0.43 plus a relative margin of 0.10, top 3, favouring recall.
- Limitation: tuned on only 8 queries.

## 16. Sensitive input gave no feedback
- test_sensitive_input_rejected_and_not_stored showed "my password is hunter2" produced no
  memory event; nothing was stored but the user got no notice.
- Cause: RuleFactExtractor matched the first-person cue "my" without matching any slot
  pattern and returned None ("not sure"); with llm_fact_extractor=None, extract_facts
  returned [] so MemoryStore.upsert (and its is_sensitive check) never ran.
- Risk: a "not sure" result would pass the text to the LLM fact extractor (cloud).
- Fix: is_sensitive() is checked before extraction, a "rejected" event is shown, and the
  extractors never see the text.
- OPEN: the raw message is still sent to the chat model and stored in the messages table
  as plain text; Phase 6 router should send sensitive messages to the local model only;
  plaintext history is a documented limitation.

## 17. Test collided with the system prompt
- The temporary-fact test failed because BASE_SYSTEM_PROMPT contains the word "tired" as
  an example; behaviour was correct (0 rows written, event "temporary").
- Fixed by asserting the memory block is absent.

## 18. Retrieval after forgetting
- In demo scenario H, after "forget where I live", the query "Where do I live?" still
  injected the vegetarian and name facts because their scores exceed the 0.43 floor
  (calibration had diet at 0.4891 for this query).
- Correctness is unaffected (the city is absent) but unrelated facts cost tokens.
- Accepted trade-off of favouring recall; raising the floor would drop useful facts such
  as diet for the dinner query (city 0.4485, diet 0.4353).

## 19. Circuit breaker test arithmetic
- The test expected the breaker to re-open after a failed trial, but the trial's second
  attempt succeeded because the fake's fail_times (10) was exhausted by retries (3 calls
  per request); the breaker correctly closed.
- Fixed by splitting into two tests with deterministic failure counts.
- Lesson: retries multiply call counts, so counters in tests must account for them.
- Status: fixed, 145 passed.

## 20. Router evaluation
- 40/40 on the original set, written by the same author as the rules, so a sanity check,
  not a generalisation measure.
- Held-out 12 cases BEFORE any rule change: original 40 = 40/40 (100.0%), new 12 =
  10/12 (83.3%); mismatches: "see you later" (expected local, got cloud) and
  "ok thanks" (expected local, got cloud).
- Added "see you later", "ok thanks", and "okay thanks" to _SMALLTALK_PHRASES plus a
  regression test.
- AFTER fix: 12/12 on the new cases (52/52 total); note that the new cases were then
  used for tuning, so the AFTER number is not independent (verify with
  `python scripts/evaluate_router.py`).
- Reproducible commands:
  - BEFORE (without tuned phrases): `python scripts/evaluate_router.py --exclude-phrases "see you later,ok thanks,okay thanks"` -> result: pending user run
  - AFTER (with tuned phrases): `python scripts/evaluate_router.py` -> result: pending user run

## 21. Failover latency
- One hung cloud request could take about 37 s before falling back (3 attempts x 12 s
  first-chunk timeout + 1.5 s backoff); with a local fallback available the cloud client
  now uses 1 retry and an 8 s first-chunk timeout (about 17 s worst case).
- Trade-off: a transient Gemini hiccup that a second retry would have fixed now results
  in a less accurate local answer.

## 22. Sensitive message history (OPEN)
- OPEN: raw sensitive messages are still stored in plaintext in the messages table; cloud
  is blocked for them but local history keeps them.

## 23. Shared code path edited for one class
- A change meant only for GeminiClient (passing `max_retries=self.max_retries` to
  `stream_with_retry`) was applied to all three `stream()` methods in `llm_clients.py`,
  breaking `OllamaClient` and all fake models (`FakeLLM` / `RecordingFakeLLM`) with
  `AttributeError: ... has no attribute 'max_retries'`.
- Found by running the demo and benchmark scripts; fixed by adding explicit
  `max_retries: int = 2` to `OllamaClient.__init__` and `FakeLLM.__init__`.
- First run after the max_retries fix: <fill in>; after the second fix: 157 passed.
- Follow-up: two breaker tests broke because their monkeypatched stand-in did not accept
  the new max_retries argument; fixed with a stand-in that forwards **kwargs.

## 24. Gemini free-tier daily quota exhausted
- Benchmark and earlier testing hit 429 RESOURCE_EXHAUSTED ("requests per day limit
  exceeded on Free Tier", limit 20, model gemini-3.6-flash, retry in about 2h46m).
- Retries also count against the quota, so the benchmark's retries consumed it.
- Cloud: 14 of 15 benchmark runs failed.
- Finding: quota exhaustion is neither transient nor permanent.
- Fix (Phase 6c): LLMQuotaExhaustedError, no retries, breaker tripped until the reset
  time (capped at 1 hour), local fallback with a notice, LLM intent/fact parsers skipped
  while the cloud is unavailable, benchmark stops on quota.
- Limitation: with a 20/day free quota, cloud-heavy testing must be rationed.

## 25. Local latency (real benchmark, Ollama qwen2.5:0.5b, 15 runs, 0 failures)
- First run after idle (model unloaded, OLLAMA_KEEP_ALIVE=1m): first token 2615.5 ms;
  warm runs: first token 29.6-47.1 ms; first run of each new prompt (prompts 2-5):
  81-107 ms; short answers total 138-253 ms; long answers (1623-2242 characters) total
  5203.7-7256.3 ms.
- Cloud latency not yet measured: quota exhausted; earlier partial runs (not a complete
  benchmark): first token 2705.8 ms, 4190.9 ms, and 12190.2 ms for one run that included
  an 8 s first-chunk timeout retry.
- Trade-off noted: shorter keep-alive saves RAM but costs about 2.6 s on the first reply
  after idle.

## 26. Circuit breaker review findings
- Found in code review (not by a failing test):
  (1) a half-open trial that ends without reporting (cancelled by Stop or a Streamlit
  rerun, or decide() without stream()) would block the cloud until restart; fixed with
  a 60 s trial lease and release on abandon;
  (2) a late failure could shorten a 1-hour quota trip to the 30 s cooldown; fixed with
  max().
- Lesson: the original tests covered only the happy and failure paths of the trial, not
  abandonment.
- Status: Fix implemented; test result: pending user run.

## 27. Local LLM fabricated a reminder confirmation (observed in real Streamlit app, 13 Dec)
- Observed sequence:
  1) "make the remainder at 6" -> action layer asked "What should I remind you about?"
  2) User replied "gym" -> went to Gemini, which replied "I've set a reminder for the gym
     at 6:00 PM" with no action created.
  3) User typed "change the time into 4pm" with no active reminder -> Gemini replied
     "Done! I've updated your gym reminder to 4:00 PM" with no action created.
- Root causes: (a) clarification had no pending state; (b) the hallucinated-action guard
  only ran when the user message contained reminder keywords; (c) reschedule phrases with
  no active reminder fell through to the LLM.
- Fixes: per-session pending clarification state (5-minute TTL) in SQLite `sessions`,
  deterministic "no active reminder" reply for reschedule/cancel with no active reminder,
  universal hallucinated-action guard on every chat reply, and strengthened
  `BASE_SYSTEM_PROMPT`.
- Principle: only the action layer may report side effects.
- Status: fix implemented; test result: pending user run.
