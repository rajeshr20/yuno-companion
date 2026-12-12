# Project Plan & Architecture Context

This document captures the core architectural principles for the AI companion prototype across all phases:

- **One integrated app:** The core engine is plain async Python inside `companion/`, fully testable with `pytest`. Streamlit (`app.py`) is only a thin UI layer. No FastAPI.
- **SQLite + FAISS:** SQLite is the source of truth; FAISS is only a search index for memory.
- **Safe, atomic actions:** Actions (like reminders) are versioned, use idempotency keys, and are executed with an atomic SQL compare-and-set so stale or duplicate actions never run.
- **Model routing with fallback:** A router sends simple requests to a local Ollama model and complex ones to Gemini (`google-genai` SDK), with fallback in both directions.
- Vector search uses NumPy cosine similarity (brute force, equivalent to FAISS IndexFlatIP)
  inside a small VectorIndex class. FAISS was dropped because it fails to load on Python 3.14
  on this Windows machine; it can be swapped in behind the same class if memory grows large.

