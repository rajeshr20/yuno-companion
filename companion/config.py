"""Configuration loading and validation for the AI companion."""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path

from dotenv import load_dotenv

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_ENV_PATH = _PROJECT_ROOT / ".env"

_PLACEHOLDER_VALUES = frozenset(
    {
        "your_key_here",
        "your_api_key_here",
        "your-api-key",
        "replace_me",
        "changeme",
        "placeholder",
        "<your_key_here>",
        "none",
        "null",
    }
)


def _is_missing_or_placeholder(value: str | None) -> bool:
    """Return True if an environment variable is unset, blank, or a placeholder."""
    if value is None:
        return True
    cleaned = value.strip()
    if not cleaned:
        return True
    return cleaned.lower() in _PLACEHOLDER_VALUES


@dataclass(frozen=True)
class Settings:
    """Validated application settings loaded from environment variables."""

    gemini_api_key: str = field(repr=False)
    gemini_model: str
    ollama_chat_model: str
    ollama_embed_model: str
    ollama_host: str
    db_path: Path
    action_delay_s: float = 5.0
    memory_min_score: float = 0.43
    memory_margin: float = 0.10
    memory_top_k: int = 3
    user_id: str = "default_user"
    router_max_local_words: int = 10
    router_complexity_threshold: int = 2
    breaker_failure_threshold: int = 3
    breaker_cooldown_s: float = 30.0
    local_health_ttl_s: float = 10.0
    cloud_max_retries: int = 1
    cloud_first_chunk_timeout_s: float = 8.0
    router_enabled: bool = True


def get_settings(env_path: Path | None = None) -> Settings:
    """Load `.env` and return validated `Settings`.

    Raises ValueError if `GEMINI_API_KEY` or `GEMINI_MODEL` is missing or
    still set to a placeholder value. Never includes the API key in errors.
    """
    target_env = env_path if env_path is not None else _DEFAULT_ENV_PATH
    if target_env.exists():
        load_dotenv(dotenv_path=target_env, override=False)
    else:
        load_dotenv(override=False)

    gemini_api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if _is_missing_or_placeholder(gemini_api_key):
        raise ValueError(
            "GEMINI_API_KEY is missing or still a placeholder. "
            "Set a valid GEMINI_API_KEY in your .env file or environment."
        )

    gemini_model = os.getenv("GEMINI_MODEL", "").strip()
    if _is_missing_or_placeholder(gemini_model):
        raise ValueError(
            "GEMINI_MODEL is missing or still a placeholder. "
            "Set a valid GEMINI_MODEL in your .env file or environment."
        )

    ollama_chat_model = os.getenv("OLLAMA_CHAT_MODEL", "").strip() or "qwen2.5:0.5b"
    ollama_embed_model = os.getenv("OLLAMA_EMBED_MODEL", "").strip() or "nomic-embed-text"
    ollama_host = os.getenv("OLLAMA_HOST", "").strip() or "http://localhost:11434"
    db_path_raw = os.getenv("DB_PATH", "").strip() or "data/companion.db"
    action_delay_raw = os.getenv("ACTION_DELAY_S", "").strip()
    action_delay_s = float(action_delay_raw) if action_delay_raw else 5.0
    memory_min_score_raw = os.getenv("MEMORY_MIN_SCORE", "").strip()
    memory_min_score = float(memory_min_score_raw) if memory_min_score_raw else 0.43
    memory_margin_raw = os.getenv("MEMORY_MARGIN", "").strip()
    memory_margin = float(memory_margin_raw) if memory_margin_raw else 0.10
    memory_top_k_raw = os.getenv("MEMORY_TOP_K", "").strip()
    memory_top_k = int(memory_top_k_raw) if memory_top_k_raw else 3
    user_id = os.getenv("USER_ID", "").strip() or "default_user"
    router_max_local_words_raw = os.getenv("ROUTER_MAX_LOCAL_WORDS", "").strip()
    router_max_local_words = int(router_max_local_words_raw) if router_max_local_words_raw else 10
    router_complexity_threshold_raw = os.getenv("ROUTER_COMPLEXITY_THRESHOLD", "").strip()
    router_complexity_threshold = (
        int(router_complexity_threshold_raw) if router_complexity_threshold_raw else 2
    )
    breaker_failure_threshold_raw = os.getenv("BREAKER_FAILURE_THRESHOLD", "").strip()
    breaker_failure_threshold = (
        int(breaker_failure_threshold_raw) if breaker_failure_threshold_raw else 3
    )
    breaker_cooldown_raw = os.getenv("BREAKER_COOLDOWN_S", "").strip()
    breaker_cooldown_s = float(breaker_cooldown_raw) if breaker_cooldown_raw else 30.0
    local_health_ttl_raw = os.getenv("LOCAL_HEALTH_TTL_S", "").strip()
    local_health_ttl_s = float(local_health_ttl_raw) if local_health_ttl_raw else 10.0
    cloud_max_retries_raw = os.getenv("CLOUD_MAX_RETRIES", "").strip()
    cloud_max_retries = int(cloud_max_retries_raw) if cloud_max_retries_raw else 1
    cloud_timeout_raw = os.getenv("CLOUD_FIRST_CHUNK_TIMEOUT_S", "").strip()
    cloud_first_chunk_timeout_s = float(cloud_timeout_raw) if cloud_timeout_raw else 8.0
    router_enabled_raw = os.getenv("ROUTER_ENABLED", "").strip().lower()
    router_enabled = (
        router_enabled_raw not in {"0", "false", "no", "off"} if router_enabled_raw else True
    )

    return Settings(
        gemini_api_key=gemini_api_key,
        gemini_model=gemini_model,
        ollama_chat_model=ollama_chat_model,
        ollama_embed_model=ollama_embed_model,
        ollama_host=ollama_host,
        db_path=Path(db_path_raw),
        action_delay_s=action_delay_s,
        memory_min_score=memory_min_score,
        memory_margin=memory_margin,
        memory_top_k=memory_top_k,
        user_id=user_id,
        router_max_local_words=router_max_local_words,
        router_complexity_threshold=router_complexity_threshold,
        breaker_failure_threshold=breaker_failure_threshold,
        breaker_cooldown_s=breaker_cooldown_s,
        local_health_ttl_s=local_health_ttl_s,
        cloud_max_retries=cloud_max_retries,
        cloud_first_chunk_timeout_s=cloud_first_chunk_timeout_s,
        router_enabled=router_enabled,
    )

