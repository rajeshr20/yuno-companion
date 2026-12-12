"""Summarize latency, first-token latency, errors, and fallbacks from request_log."""

from __future__ import annotations

from collections import defaultdict
from contextlib import closing
from pathlib import Path
import sqlite3
import sys

import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

DEFAULT_DB_PATH = _PROJECT_ROOT / "data" / "companion.db"


def _stats_summary(values: list[float]) -> tuple[str, str, str]:
    """Return formatted `(mean, p50, p95)` strings for a list of millisecond measurements."""
    if not values:
        return "-", "-", "-"
    arr = np.asarray(values, dtype=np.float64)
    mean_v = float(np.mean(arr))
    p50_v = float(np.percentile(arr, 50))
    p95_v = float(np.percentile(arr, 95))
    return f"{mean_v:.1f}", f"{p50_v:.1f}", f"{p95_v:.1f}"


def main() -> int:
    """Read `data/companion.db` request_log and print per-route summary metrics."""
    if not DEFAULT_DB_PATH.exists():
        print(f"Database not found at {DEFAULT_DB_PATH}; request_log is empty.")
        return 0

    with closing(sqlite3.connect(DEFAULT_DB_PATH)) as conn:
        conn.row_factory = sqlite3.Row
        table_exists = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='request_log'"
        ).fetchone()
        if table_exists is None:
            print("request_log table does not exist.")
            return 0

        cols = {row["name"] for row in conn.execute("PRAGMA table_info(request_log)").fetchall()}
        has_first_token = "first_token_ms" in cols
        select_cols = (
            "route, latency_ms, first_token_ms, outcome"
            if has_first_token
            else "route, latency_ms, NULL AS first_token_ms, outcome"
        )
        rows = conn.execute(f"SELECT {select_cols} FROM request_log ORDER BY id ASC").fetchall()

    if not rows:
        print("request_log is empty (0 rows).")
        return 0

    by_route: dict[str, list[sqlite3.Row]] = defaultdict(list)
    for row in rows:
        by_route[str(row["route"])].append(row)

    header = (
        f"{'route':<16} | {'count':>5} | {'lat_mean':>8} | {'lat_p50':>8} | {'lat_p95':>8} | "
        f"{'ft_mean':>8} | {'ft_p50':>8} | {'ft_p95':>8} | {'errors':>6}"
    )
    print(header)
    print("-" * len(header))

    small_sample_routes: list[str] = []
    total_fallbacks = 0

    for route in sorted(by_route):
        route_rows = by_route[route]
        count = len(route_rows)
        if count < 10:
            small_sample_routes.append(f"{route} ({count})")
        if route in ("local_fallback", "cloud_fallback"):
            total_fallbacks += count

        latencies = [float(r["latency_ms"]) for r in route_rows if r["latency_ms"] is not None]
        first_tokens = [
            float(r["first_token_ms"]) for r in route_rows if r["first_token_ms"] is not None
        ]
        errors = sum(
            1 for r in route_rows if str(r["outcome"]) in ("error", "privacy_blocked")
        )

        lat_mean, lat_p50, lat_p95 = _stats_summary(latencies)
        ft_mean, ft_p50, ft_p95 = _stats_summary(first_tokens)
        print(
            f"{route:<16} | {count:>5} | {lat_mean:>8} | {lat_p50:>8} | {lat_p95:>8} | "
            f"{ft_mean:>8} | {ft_p50:>8} | {ft_p95:>8} | {errors:>6}"
        )

    print(f"\nTotal fallbacks: {total_fallbacks}")
    if small_sample_routes:
        print(
            "Warning: too few samples for percentiles (<10) on: "
            + ", ".join(small_sample_routes)
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
