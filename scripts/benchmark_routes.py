"""Benchmark real local (Ollama) and cloud (Gemini) streaming latencies and save JSON results."""

from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from companion.config import get_settings  # noqa: E402
from companion.llm_clients import (  # noqa: E402
    GeminiClient,
    LLMClient,
    LLMQuotaExhaustedError,
    OllamaClient,
)

RESULTS_PATH = _PROJECT_ROOT / "docs" / "benchmark_results.json"

PROMPTS = [
    "Say hello in one sentence.",
    "What is 2+2?",
    "Name three primary colors.",
    "Explain why the sky is blue in two sentences.",
    "Give one tip for writing clean Python.",
]


def _format_reset_duration(seconds: float | None) -> str:
    """Format retry_after_s into a human-readable duration string."""
    if seconds is None:
        return "unknown"
    total_s = int(round(seconds))
    if total_s >= 3600:
        hours, rem = divmod(total_s, 3600)
        mins = rem // 60
        return f"{hours}h{mins:02d}m"
    if total_s >= 60:
        return f"{total_s // 60}m"
    return f"{total_s}s"


async def _run_once(
    client: LLMClient,
    route_label: str,
    prompt_idx: int,
    run_idx: int,
    prompt: str,
    *,
    cold_start: bool = False,
) -> tuple[dict[str, Any], LLMQuotaExhaustedError | None]:
    """Execute one streaming call and return `(record, quota_exc_if_any)`."""
    start = time.perf_counter()
    first_token_ms: float | None = None
    chunks: list[str] = []
    tag = " [cold start]" if cold_start else ""
    try:
        async for chunk in client.stream([{"role": "user", "content": prompt}]):
            if first_token_ms is None:
                first_token_ms = (time.perf_counter() - start) * 1000.0
            chunks.append(chunk)
        total_ms = (time.perf_counter() - start) * 1000.0
        ft_str = f"{first_token_ms:.1f}ms" if first_token_ms is not None else "n/a"
        print(
            f"[{route_label}] prompt={prompt_idx + 1} run={run_idx + 1}{tag}: "
            f"OK first_token={ft_str} total={total_ms:.1f}ms chars={sum(len(c) for c in chunks)}"
        )
        return (
            {
                "route": route_label,
                "model": client.name,
                "prompt_index": prompt_idx,
                "run": run_idx + 1,
                "cold_start": cold_start,
                "ok": True,
                "first_token_ms": round(first_token_ms, 2) if first_token_ms is not None else None,
                "total_ms": round(total_ms, 2),
                "error": None,
            },
            None,
        )
    except LLMQuotaExhaustedError as exc:
        total_ms = (time.perf_counter() - start) * 1000.0
        short_err = f"{type(exc).__name__}: {str(exc)[:120]}"
        print(
            f"[{route_label}] prompt={prompt_idx + 1} run={run_idx + 1}{tag}: "
            f"FAILED total={total_ms:.1f}ms error={short_err}"
        )
        return (
            {
                "route": route_label,
                "model": client.name,
                "prompt_index": prompt_idx,
                "run": run_idx + 1,
                "cold_start": cold_start,
                "ok": False,
                "first_token_ms": None,
                "total_ms": round(total_ms, 2),
                "error": short_err,
            },
            exc,
        )
    except Exception as exc:
        total_ms = (time.perf_counter() - start) * 1000.0
        short_err = f"{type(exc).__name__}: {str(exc)[:120]}"
        print(
            f"[{route_label}] prompt={prompt_idx + 1} run={run_idx + 1}{tag}: "
            f"FAILED total={total_ms:.1f}ms error={short_err}"
        )
        return (
            {
                "route": route_label,
                "model": client.name,
                "prompt_index": prompt_idx,
                "run": run_idx + 1,
                "cold_start": cold_start,
                "ok": False,
                "first_token_ms": round(first_token_ms, 2) if first_token_ms is not None else None,
                "total_ms": round(total_ms, 2),
                "error": short_err,
            },
            None,
        )


def _metric_stats(values: list[float]) -> tuple[str, str, str]:
    """Return `(mean, min, max)` formatted strings or dashes when empty."""
    if not values:
        return "-", "-", "-"
    arr = np.asarray(values, dtype=np.float64)
    return f"{float(np.mean(arr)):.1f}", f"{float(np.min(arr)):.1f}", f"{float(np.max(arr)):.1f}"


def print_summary_table(runs: list[dict[str, Any]]) -> None:
    """Print per-route success/fail counts and latency stats over successful runs only."""
    routes_seen = sorted({str(r["route"]) for r in runs})
    header = (
        f"{'route':<8} | {'ok':>4} | {'fail':>4} | "
        f"{'ft_mean':>8} | {'ft_min':>8} | {'ft_max':>8} | "
        f"{'tot_mean':>8} | {'tot_min':>8} | {'tot_max':>8}"
    )
    print("\n" + header)
    print("-" * len(header))

    low_sample_routes: list[str] = []
    for route in routes_seen:
        route_runs = [r for r in runs if r["route"] == route]
        ok_runs = [r for r in route_runs if r["ok"]]
        fail_count = len(route_runs) - len(ok_runs)
        if len(ok_runs) < 5:
            low_sample_routes.append(f"{route} ({len(ok_runs)})")

        fts = [float(r["first_token_ms"]) for r in ok_runs if r["first_token_ms"] is not None]
        tots = [float(r["total_ms"]) for r in ok_runs if r["total_ms"] is not None]
        ft_mean, ft_min, ft_max = _metric_stats(fts)
        tot_mean, tot_min, tot_max = _metric_stats(tots)
        print(
            f"{route:<8} | {len(ok_runs):>4} | {fail_count:>4} | "
            f"{ft_mean:>8} | {ft_min:>8} | {ft_max:>8} | "
            f"{tot_mean:>8} | {tot_min:>8} | {tot_max:>8}"
        )

    if low_sample_routes:
        print(
            "Warning: too few samples to compare (<5 successful runs) on: "
            + ", ".join(low_sample_routes)
        )


async def run_benchmark(
    local_client: LLMClient | None,
    cloud_client: LLMClient | None,
    prompts: list[str],
    runs_per_prompt: int,
    *,
    cold: bool = False,
) -> dict[str, Any]:
    """Run local and/or cloud benchmarks, stopping cloud immediately on quota exhaustion."""
    runs: list[dict[str, Any]] = []
    cloud_skipped: dict[str, Any] | None = None

    if local_client is not None:
        if cold:
            print("Sleeping 70 seconds so Ollama unloads any warm model (OLLAMA_KEEP_ALIVE=1m)...")
            await asyncio.sleep(70.0)
        for p_idx, prompt in enumerate(prompts):
            for r_idx in range(runs_per_prompt):
                is_cold = cold and p_idx == 0 and r_idx == 0
                rec, _ = await _run_once(
                    local_client,
                    "local",
                    p_idx,
                    r_idx,
                    prompt,
                    cold_start=is_cold,
                )
                runs.append(rec)

    if cloud_client is not None:
        stop_cloud = False
        for p_idx, prompt in enumerate(prompts):
            if stop_cloud:
                break
            for r_idx in range(runs_per_prompt):
                rec, quota_exc = await _run_once(
                    cloud_client,
                    "cloud",
                    p_idx,
                    r_idx,
                    prompt,
                    cold_start=False,
                )
                runs.append(rec)
                if quota_exc is not None:
                    resets_in = _format_reset_duration(quota_exc.retry_after_s)
                    print(
                        f"CLOUD QUOTA EXHAUSTED - remaining cloud runs skipped "
                        f"(resets in about {resets_in})"
                    )
                    total_planned = len(prompts) * runs_per_prompt
                    completed_cloud = sum(1 for r in runs if r["route"] == "cloud")
                    cloud_skipped = {
                        "reason": "quota_exhausted",
                        "retry_after_s": quota_exc.retry_after_s,
                        "skipped_runs": total_planned - completed_cloud,
                    }
                    stop_cloud = True
                    break

    print_summary_table(runs)
    return {
        "date": datetime.now(timezone.utc).isoformat(),
        "local_model": local_client.name if local_client is not None else None,
        "cloud_model": cloud_client.name if cloud_client is not None else None,
        "cold_flag": cold,
        "prompts": prompts,
        "runs": runs,
        "cloud_skipped": cloud_skipped,
    }


async def main(
    *,
    runs: int = 3,
    prompts_count: int = 5,
    cold: bool = False,
    cloud_only: bool = False,
    local_only: bool = False,
) -> int:
    """Load real clients from settings, run benchmark, and write docs/benchmark_results.json."""
    settings = get_settings()
    selected_prompts = PROMPTS[: max(1, min(prompts_count, len(PROMPTS)))]

    local_client: LLMClient | None = None
    cloud_client: LLMClient | None = None
    if not cloud_only:
        local_client = OllamaClient(
            host=settings.ollama_host,
            chat_model=settings.ollama_chat_model,
            embed_model=settings.ollama_embed_model,
        )
    if not local_only:
        cloud_client = GeminiClient(
            api_key=settings.gemini_api_key,
            model=settings.gemini_model,
            first_chunk_timeout_s=settings.cloud_first_chunk_timeout_s,
            max_retries=0,
        )

    payload = await run_benchmark(
        local_client=local_client,
        cloud_client=cloud_client,
        prompts=selected_prompts,
        runs_per_prompt=max(1, runs),
        cold=cold,
    )
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved raw benchmark results to {RESULTS_PATH}")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark local vs cloud LLM streaming.")
    parser.add_argument("--runs", type=int, default=3, help="Runs per prompt (default 3).")
    parser.add_argument("--prompts", type=int, default=5, help="Number of prompts (default 5).")
    parser.add_argument("--cloud-only", action="store_true", help="Run cloud benchmarks only.")
    parser.add_argument("--local-only", action="store_true", help="Run local benchmarks only.")
    parser.add_argument(
        "--cold",
        action="store_true",
        help="Sleep 70s before local runs to measure Ollama cold start.",
    )
    args = parser.parse_args()
    if args.cloud_only and args.local_only:
        parser.error("--cloud-only and --local-only cannot be used together.")
    raise SystemExit(
        asyncio.run(
            main(
                runs=args.runs,
                prompts_count=args.prompts,
                cold=args.cold,
                cloud_only=args.cloud_only,
                local_only=args.local_only,
            )
        )
    )
