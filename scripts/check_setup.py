"""Environment and service connectivity verification script."""

from __future__ import annotations

import asyncio
import importlib
import os
from pathlib import Path
import sys

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from companion.config import get_settings  # noqa: E402

_PACKAGE_IMPORT_MAP: dict[str, str] = {
    "google-genai": "google.genai",
    "ollama": "ollama",
    "streamlit": "streamlit",
    "faiss-cpu": "faiss",
    "numpy": "numpy",
    "pydantic": "pydantic",
    "python-dotenv": "dotenv",
    "pytest": "pytest",
    "pytest-asyncio": "pytest_asyncio",
}


def _sanitize_error(exc: Exception, secret: str | None = None) -> str:
    """Format an exception message while ensuring secrets are never leaked."""
    msg = str(exc) or exc.__class__.__name__
    if secret:
        msg = msg.replace(secret, "[REDACTED]")
    return msg


def _record(results: list[bool], name: str, passed: bool, reason: str) -> None:
    status = "PASS" if passed else "FAIL"
    print(f"{status} [{name}]: {reason}")
    results.append(passed)


def check_python_version(results: list[bool]) -> None:
    """Check that Python is 3.11 or newer."""
    ver = sys.version_info
    ver_str = f"{ver.major}.{ver.minor}.{ver.micro}"
    if (ver.major, ver.minor) >= (3, 11):
        _record(results, "python_version", True, f"Python {ver_str} (>= 3.11)")
    else:
        _record(results, "python_version", False, f"Python {ver_str} (< 3.11 required)")


def check_requirements_imports(results: list[bool]) -> None:
    """Check that every package listed in requirements.txt can be imported."""
    req_path = PROJECT_ROOT / "requirements.txt"
    if not req_path.exists():
        _record(results, "requirements_imports", False, "requirements.txt not found")
        return

    packages = [
        line.strip()
        for line in req_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    failed: list[str] = []
    for pkg in packages:
        module_name = _PACKAGE_IMPORT_MAP.get(pkg, pkg.replace("-", "_"))
        try:
            importlib.import_module(module_name)
        except Exception as exc:
            failed.append(f"{pkg} ({module_name}: {exc.__class__.__name__})")

    if failed:
        _record(
            results,
            "requirements_imports",
            False,
            f"Failed to import: {', '.join(failed)}",
        )
    else:
        _record(
            results,
            "requirements_imports",
            True,
            f"All {len(packages)} packages imported successfully",
        )


async def check_gemini(results: list[bool]) -> None:
    """Check Gemini API connectivity with a 10-second timeout."""
    api_key: str | None = None
    try:
        settings = get_settings()
        api_key = settings.gemini_api_key
        from google import genai

        client = genai.Client(api_key=settings.gemini_api_key)
        response = await asyncio.wait_for(
            client.aio.models.generate_content(
                model=settings.gemini_model,
                contents="Reply with the word OK",
            ),
            timeout=10.0,
        )
        text = (response.text or "").strip()
        if text:
            _record(
                results,
                "gemini_chat",
                True,
                f"Model '{settings.gemini_model}' replied: {text[:80]!r}",
            )
        else:
            _record(results, "gemini_chat", False, "Gemini returned an empty response")
    except TimeoutError:
        _record(results, "gemini_chat", False, "Timed out after 10 seconds")
    except Exception as exc:
        _record(results, "gemini_chat", False, _sanitize_error(exc, api_key))


def _load_ollama_env() -> tuple[str, str, str]:
    """Load Ollama settings from .env/environment even if Gemini config is incomplete."""
    env_path = PROJECT_ROOT / ".env"
    if env_path.exists():
        load_dotenv(dotenv_path=env_path, override=False)
    else:
        load_dotenv(override=False)
    host = os.getenv("OLLAMA_HOST", "").strip() or "http://localhost:11434"
    chat_model = os.getenv("OLLAMA_CHAT_MODEL", "").strip() or "qwen2.5:0.5b"
    embed_model = os.getenv("OLLAMA_EMBED_MODEL", "").strip() or "nomic-embed-text"
    return host, chat_model, embed_model


async def check_ollama_chat(results: list[bool]) -> None:
    """Check Ollama chat model connectivity with a 60-second timeout."""
    host, chat_model, _ = _load_ollama_env()
    try:
        import ollama

        client = ollama.AsyncClient(host=host, timeout=60.0)
        response = await asyncio.wait_for(
            client.chat(
                model=chat_model,
                messages=[{"role": "user", "content": "Say hi"}],
            ),
            timeout=60.0,
        )
        content = ""
        if hasattr(response, "message") and response.message is not None:
            content = (response.message.content or "").strip()
        elif isinstance(response, dict):
            content = str(response.get("message", {}).get("content", "")).strip()

        if content:
            _record(
                results,
                "ollama_chat",
                True,
                f"Model '{chat_model}' replied: {content[:80]!r}",
            )
        else:
            _record(results, "ollama_chat", False, "Ollama returned an empty response")
    except TimeoutError:
        _record(results, "ollama_chat", False, "Timed out after 60 seconds")
    except Exception as exc:
        _record(results, "ollama_chat", False, _sanitize_error(exc))


async def check_ollama_embed(results: list[bool]) -> None:
    """Check Ollama embedding model returns a vector and print its length."""
    host, _, embed_model = _load_ollama_env()
    try:
        import ollama

        client = ollama.AsyncClient(host=host, timeout=60.0)
        response = await asyncio.wait_for(
            client.embed(model=embed_model, input="hello"),
            timeout=60.0,
        )
        embeddings = None
        if hasattr(response, "embeddings"):
            embeddings = response.embeddings
        elif isinstance(response, dict):
            embeddings = response.get("embeddings")

        if embeddings and len(embeddings) > 0 and len(embeddings[0]) > 0:
            vec_len = len(embeddings[0])
            _record(
                results,
                "ollama_embed",
                True,
                f"Model '{embed_model}' returned vector of length {vec_len}",
            )
        else:
            _record(results, "ollama_embed", False, "Ollama returned empty embeddings")
    except TimeoutError:
        _record(results, "ollama_embed", False, "Timed out after 60 seconds")
    except Exception as exc:
        _record(results, "ollama_embed", False, _sanitize_error(exc))


async def main() -> int:
    """Run all setup checks sequentially and return 0 if all pass."""
    results: list[bool] = []
    check_python_version(results)
    check_requirements_imports(results)
    await check_gemini(results)
    await check_ollama_chat(results)
    await check_ollama_embed(results)

    passed_count = sum(1 for r in results if r)
    print(f"\nSummary: {passed_count}/{len(results)} checks passed.")
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))

