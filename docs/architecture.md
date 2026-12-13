# YUNO Companion Architecture

## Overview

YUNO is built as an async Python core (`companion/`) backed by SQLite (`companion/database.py`) as the single source of truth, with a thin Streamlit UI (`app.py`).

```text
Streamlit UI (app.py)
  └── AgentManager (companion/agent_manager.py)
        ├── RuleIntentParser / LLMIntentParser (companion/intent.py)
        ├── ActionManager (companion/action_manager.py)  --> SQLite (actions)
        ├── RuleFactExtractor / LLMFactExtractor + MemoryStore (companion/memory.py) --> SQLite (memories) + VectorIndex
        └── ModelRouter + CircuitBreaker (companion/model_router.py)
              ├── Local: OllamaClient (qwen2.5:0.5b / nomic-embed-text)
              └── Cloud: GeminiClient (google-genai)
```

## Reliability

- **Atomic staleness & interruption:** Each turn increments `sessions.latest_seq` (`next_seq`) and inserts an `interrupted` placeholder; only if `is_latest_seq` holds on completion is the reply promoted to `complete` (otherwise `discarded`).
- **Compare-and-set actions:** Reminders are versioned (`PENDING` -> `SUPERSEDED` / `EXECUTED` / `CANCELLED`) with idempotency keys and atomic `UPDATE ... WHERE status='PENDING'` execution.
- **No fabricated side effects:** Only the action layer may report side effects; chat replies that claim an action without one in that turn are overwritten.
- **Circuit breaker & privacy:** Sensitive messages are never sent to the cloud or cloud extractors; cloud failures and 429 daily quota exhaustion trip `CircuitBreaker` and fall back locally.
