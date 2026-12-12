"""Manual CLI script to stream a response from Gemini or Ollama."""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path
import sys
import time

# Allow running directly as `python scripts/try_stream.py` from repo root.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from companion.config import get_settings
from companion.llm_clients import LLMError, build_clients


async def _run(provider: str, question: str) -> int:
    settings = get_settings()
    gemini_client, ollama_client = build_clients(settings)
    client = gemini_client if provider == "gemini" else ollama_client

    messages = [{"role": "user", "content": question}]
    start = time.perf_counter()

    try:
        async for chunk in client.stream(messages):
            print(chunk, end="", flush=True)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        print(f"\n\n[model={client.name} | latency={elapsed_ms:.1f} ms]")
        return 0
    except (asyncio.CancelledError, KeyboardInterrupt):
        print("\nInterrupted by user")
        return 130
    except LLMError as exc:
        print(f"\nLLM error ({client.name}): {exc}", file=sys.stderr)
        return 1


def main() -> int:
    """Parse CLI arguments and stream an LLM response to stdout."""
    parser = argparse.ArgumentParser(description="Stream a question to Gemini or Ollama.")
    parser.add_argument("provider", choices=["gemini", "ollama"], help="LLM backend to use.")
    parser.add_argument("question", help="Prompt text to send to the model.")
    args = parser.parse_args()

    try:
        return asyncio.run(_run(args.provider, args.question))
    except KeyboardInterrupt:
        print("\nInterrupted by user")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
