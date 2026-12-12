"""Calibration script to inspect real Ollama cosine scores across relevant and unrelated queries."""

from __future__ import annotations

import asyncio
from pathlib import Path
import sys
import tempfile

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from companion.config import get_settings  # noqa: E402
from companion.database import Database  # noqa: E402
from companion.llm_clients import OllamaClient  # noqa: E402
from companion.memory import Fact, MemoryStore  # noqa: E402

SAMPLE_FACTS = [
    Fact(key="name", value="Rajesh", scope="persistent"),
    Fact(key="city", value="Bangalore", scope="persistent"),
    Fact(key="diet", value="vegetarian", scope="persistent"),
    Fact(key="workplace", value="Acme Robotics", scope="persistent"),
    Fact(key="favorite_color", value="blue", scope="persistent"),
    Fact(key="sister_name", value="Ananya", scope="persistent"),
]

SAMPLE_QUERIES = [
    "Where do I live?",
    "What is my name?",
    "Suggest a dinner spot for me",
    "Where do I work?",
    "What color should I pick for my notebook?",
    "Who is my sister?",
    "What is 2+2?",
    "Tell me a joke",
]


async def main() -> int:
    """Embed sample facts into a temporary DB and print cosine similarity scores per query."""
    settings = get_settings()
    client = OllamaClient(
        host=settings.ollama_host,
        chat_model=settings.ollama_chat_model,
        embed_model=settings.ollama_embed_model,
    )
    if not await client.is_available():
        print("Ollama server is not reachable at", client.host)
        return 1

    with tempfile.TemporaryDirectory() as tmp_dir:
        db = Database(Path(tmp_dir) / "calibrate.db")
        store = MemoryStore(db=db, embedder=client, user_id="calibrate_user")

        for idx, fact in enumerate(SAMPLE_FACTS, start=1):
            await store.upsert(fact, session_id="cal", request_id=f"cal-{idx}")

        for query in SAMPLE_QUERIES:
            hits = await store.retrieve(query, k=len(SAMPLE_FACTS), min_score=-1.0)
            print(f"\nQuery: {query!r}")
            print(f"{'key':<18} | {'value':<18} | {'score':>7} | {'method':<8}")
            print("-" * 60)
            for hit in hits:
                print(
                    f"{hit['key']:<18} | {hit['value']:<18.18} | "
                    f"{hit['score']:>7.4f} | {hit['method']:<8}"
                )

    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
