# YUNO Companion — Demo Video Script (5–6 Minutes)

## 1. Intro & Architecture (0:00 – 0:25)
- **Show:** Slide or [docs/architecture.md](architecture.md) / project overview.
- **Say:** "This is YUNO, a local-first AI companion built in Python and Streamlit. It handles real-time streaming with safe interruption, versioned reminders with atomic compare-and-set execution, long-term semantic memory in SQLite + NumPy, and a local/cloud model router with a circuit breaker and privacy guard."

## 2. Live App: Versioned Reminders (0:25 – 1:25)
- **Open:** `.venv\Scripts\python.exe -m streamlit run app.py`
- **Type:** `Remind me to call Rahul at 6 PM`
- **Point at:**
  - Instant deterministic reply (no LLM call needed) and `st.success` action badge.
  - Sidebar **Reminders** panel showing `#1 v1  call Rahul @ 6:00 PM  PENDING` (`🟡`).
- **Type (within 5 seconds):** `Actually make that 7 PM`
- **Point at:**
  - Sidebar **Reminders** panel updating: `v1` is `⚪` struck-through (`SUPERSEDED`), `v2` is `🟡` `PENDING` at `7:00 PM`.
  - Wait ~5 seconds for the `@st.fragment(run_every=2)` sweep: `v2` flips to `🟢` `EXECUTED`.

## 3. Interruption & Stale Discard (1:25 – 2:15)
- **Type:** `Write a detailed 500-word essay about the history of railways.`
- **Action:** While tokens are streaming, immediately send a new message: `Stop, just tell me one fact about trains.` (or click **Stop**).
- **Point at:**
  - The older essay stops and stays marked `interrupted` in the DB/UI (and is excluded from future LLM context).
  - The new instruction completes cleanly.

## 4. Long-Term Memory & Privacy (2:15 – 3:25)
- **Type:** `I live in Chennai`
  - **Point at:** Caption `Remembered: city = Chennai` and sidebar **Memory** listing `city: Chennai (v1)`.
- **Type:** `Actually I moved to Bangalore`
  - **Point at:** Caption `Updated: city: Chennai -> Bangalore`, sidebar **Memory** showing `city: Bangalore (v2)`, and expand **History** to show `~~city: Chennai (v1)~~`.
- **Type:** `I am tired today`
  - **Point at:** Caption `Temporary, not saved` — nothing added to sidebar **Memory**.
- **Type:** `my password is hunter2`
  - **Point at:** Caption `Not saved (looks sensitive)` — blocked before any extractor runs.

## 5. Model Routing & Privacy Isolation (3:25 – 4:10)
- **Type:** `hi`
  - **Point at:** Route caption `⚡ local · qwen2.5:0.5b · simple smalltalk` and sidebar **Router** counter `local` incrementing.
- **Type:** `Explain the difference between TCP and UDP with examples`
  - **Point at:** Route caption `☁️ cloud · <gemini_model> · keyword:explain, keyword:difference between` (or quota fallback notice if free-tier quota is exhausted).
- **Type:** `my api key is sk-12345 and explain RSA`
  - **Point at:** Route caption `⚡ local · qwen2.5:0.5b · sensitive: cloud forbidden` — never sent to cloud.

## 6. Network Failure & Local Fallback (4:10 – 4:50)
- **Action:** Turn Wi-Fi off (or toggle **Simulate cloud outage (demo)** in the sidebar).
- **Type:** `What is the capital of France?`
- **Point at:**
  - Fallback warning banner (`Answered by a small local model because the cloud model is unavailable; it may be less accurate.`) and `⚡ local` caption.
  - Sidebar **Router** showing `Fallbacks: cloud->local` incrementing and breaker state.
- **Action:** Turn Wi-Fi back on.

## 7. Terminal Verification (4:50 – 5:25)
- **Run in external PowerShell:**
  - `.venv\Scripts\python.exe scripts/demo_scenarios.py` -> point at `ALL SCENARIOS PASSED` and the action/memory tables for Scenarios A–K.
  - `.venv\Scripts\python.exe -m pytest` -> point at all tests passing.

## 8. Closing & Honest Limitations (5:25 – 5:55)
- **Say:** "Key limitations to note: action execution is at-most-once without an external `EXECUTING` state; memory cutoffs were tuned on 8 sample queries; the 0.5B local model has a ~2.6 s cold start after idle; free-tier Gemini quota is 20 requests/day; and sensitive messages are still stored in plaintext in local SQLite history."
