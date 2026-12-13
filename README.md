# YUNO Companion

YUNO is a local-first AI companion built with plain async Python and a thin Streamlit UI.
It combines streaming chat with safe interruption, atomic versioned reminders, and long-term semantic memory.
A complexity- and privacy-aware router directs trivial or sensitive turns to local Ollama and complex turns to Gemini with circuit-breaker fallback.

## Features (Mapped to Tasks 1–5)

- **Task 1 — Streaming Chat & Interruption (`companion/agent_manager.py`, `companion/llm_clients.py`):** Async token streaming with separate first-chunk and idle timeouts, safe mid-stream interruption (`interrupted` status), and atomic sequence-number (`next_seq` / `is_latest_seq`) staleness checks so superseded replies are marked `discarded`.
- **Task 2 — Versioned Atomic Actions (`companion/action_manager.py`, `companion/intent.py`):** Deterministic + LLM-fallback reminder parsing (`create`, `modify`, `cancel`) with idempotency keys, version chains (`PENDING` -> `SUPERSEDED` / `EXECUTED` / `CANCELLED`), and compare-and-set execution.
- **Task 3 — Long-Term Semantic Memory (`companion/memory.py`):** Rule + LLM fact extraction, sensitive-input rejection, temporary-state filtering, versioned SQLite persistence, and NumPy cosine-similarity retrieval (`VectorIndex`) with keyword fallback.
- **Task 4 — Hybrid Model Routing & Resilience (`companion/model_router.py`):** Routes smalltalk and sensitive inputs to local Ollama and complex queries to Gemini, with a thread-safe `CircuitBreaker` (including half-open trial leases and 429 quota tripping) and pre-first-chunk fallback.
- **Task 5 — Reliability & Observability (`companion/database.py`, `scripts/`):** Request logging with `first_token_ms`, offline evaluation (`evaluate_router.py`), latency benchmarking (`benchmark_routes.py`), and end-to-end scenario verification (`demo_scenarios.py`).

## Architecture Overview

SQLite (`companion/database.py`) is the single source of truth for sessions, messages, versioned actions, memories, and request logs. `AgentManager` orchestrates each turn asynchronously, using `ActionManager`, `MemoryStore`, and `ModelRouter` while Streamlit (`app.py`) renders state from the database. See [docs/architecture.md](docs/architecture.md) for the full architecture diagram and design details.

### Reliability

Replies that claim an action was done are blocked unless the action layer actually created or changed an action in that turn.

## Prerequisites

- **OS:** Windows
- **Python:** 3.14
- **Ollama:** Installed locally with `qwen2.5:0.5b` (chat) and `nomic-embed-text` (embeddings)
- **Gemini API Key:** From Google AI Studio

## Setup

Run all commands from the repository root using `.venv\Scripts\python.exe -m ...`:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
copy .env.example .env
ollama pull qwen2.5:0.5b
ollama pull nomic-embed-text
```

Edit `.env` to set your `GEMINI_API_KEY` and `GEMINI_MODEL`.

## Environment Variables (`.env.example`)

| Variable | Default | Purpose |
| --- | --- | --- |
| `GEMINI_API_KEY` | `your_key_here` | Google Gemini API key (required) |
| `GEMINI_MODEL` | *(empty)* | Must be set; name a model available to your key, e.g. the one passed by `scripts/check_setup.py` |
| `OLLAMA_CHAT_MODEL` | `qwen2.5:0.5b` | Local Ollama chat model name |
| `OLLAMA_EMBED_MODEL` | `nomic-embed-text` | Local Ollama embedding model name |
| `OLLAMA_HOST` | `http://localhost:11434` | Local Ollama server URL |
| `DB_PATH` | `data/companion.db` | SQLite database file path |
| `ACTION_DELAY_S` | `5` | Grace window (seconds) before `PENDING` reminders execute |
| `MEMORY_MIN_SCORE` | `0.43` | Minimum cosine similarity floor for semantic memory retrieval |
| `MEMORY_MARGIN` | `0.10` | Relative cutoff margin below top memory score |
| `MEMORY_TOP_K` | `3` | Maximum number of memories injected per turn |
| `USER_ID` | `default_user` | User identifier for cross-session memory persistence |
| `ROUTER_MAX_LOCAL_WORDS` | `10` | Maximum word count for local smalltalk routing |
| `ROUTER_COMPLEXITY_THRESHOLD` | `2` | Complexity score threshold for cloud routing |
| `BREAKER_FAILURE_THRESHOLD` | `3` | Consecutive cloud failures before opening the circuit breaker |
| `BREAKER_COOLDOWN_S` | `30` | Circuit breaker cooldown duration in seconds |
| `LOCAL_HEALTH_TTL_S` | `10` | Cache TTL (seconds) for local Ollama health checks |
| `CLOUD_MAX_RETRIES` | `1` | Retry count for Gemini when `ROUTER_ENABLED=true` |
| `CLOUD_FIRST_CHUNK_TIMEOUT_S` | `8` | First-chunk timeout (seconds) for Gemini when routing |
| `ROUTER_ENABLED` | `true` | Enable (`true`) or bypass (`false`) `ModelRouter` |

## Running the App

```powershell
.venv\Scripts\python.exe -m streamlit run app.py
```

### Try It

1. Type `Remind me to call Rahul at 6 PM`
2. Within 5 seconds, type `Actually make that 7 PM`
3. Watch the sidebar **Reminders** panel supersede `v1` (`18:00`) and execute `v2` (`19:00`).

## Running Tests & Scripts

```powershell
.venv\Scripts\python.exe -m pytest
.venv\Scripts\python.exe scripts/check_setup.py
.venv\Scripts\python.exe scripts/demo_scenarios.py
.venv\Scripts\python.exe scripts/evaluate_router.py
.venv\Scripts\python.exe scripts/benchmark_routes.py
```

## Project Layout

```text
yuno-companion/
├── app.py                  # Thin Streamlit UI entrypoint
├── companion/              # Core async engine (agent, actions, memory, router, DB, LLM clients)
├── scripts/                # Verification, calibration, evaluation, and benchmark scripts
├── tests/                  # Pytest unit and integration suite (+ tests/data/router_cases.json)
├── docs/                   # Architecture, testing notes/report, benchmarks, demo script
├── data/                   # Created locally at runtime for SQLite DBs (gitignored)
├── .env.example
├── .gitignore
├── pytest.ini
└── requirements.txt
```

## Documentation Index

- [docs/architecture.md](docs/architecture.md)
- [docs/hybrid_tradeoffs.md](docs/hybrid_tradeoffs.md)
- [docs/testing_report.md](docs/testing_report.md)
- [docs/testing_notes.md](docs/testing_notes.md)
- [docs/demo_script.md](docs/demo_script.md)

## Known Limitations

- Action execution is at-most-once (`EXECUTED` before side effects).
- Memory similarity thresholds (`0.43` / `0.10`) were tuned on 6 memories and 8 queries.
- Router evaluation was partially tuned on 3 held-out smalltalk phrases (`"see you later"`, `"ok thanks"`, `"okay thanks"`).
- Local `qwen2.5:0.5b` has lower accuracy than Gemini and a ~2.6 s cold start after idle.
- Cloud benchmarking is constrained by the Gemini free-tier daily quota (20 requests/day).
- Raw sensitive messages are blocked from cloud LLMs but still stored in plaintext in the local `messages` table.

*No secrets are committed to this repository; `.env` and `data/` are excluded via `.gitignore` and created locally at runtime.*
