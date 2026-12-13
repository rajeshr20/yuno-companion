"""Offline evaluation of ModelRouter.decide() against labelled router_cases.json."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from companion import model_router  # noqa: E402
from companion.llm_clients import FakeLLM  # noqa: E402
from companion.model_router import ModelRouter, RouterState  # noqa: E402

CASES_PATH = _PROJECT_ROOT / "tests" / "data" / "router_cases.json"


def main(exclude_phrases: list[str] | None = None) -> int:
    """Run ModelRouter.decide() over router_cases.json and print accuracy and confusion."""
    cases = json.loads(CASES_PATH.read_text(encoding="utf-8"))
    router = ModelRouter(
        local=FakeLLM(chunks=["ok"], name="local-fake"),
        cloud=FakeLLM(chunks=["ok"], name="cloud-fake"),
        state=RouterState(),
    )

    orig_phrases = model_router._SMALLTALK_PHRASES
    if exclude_phrases:
        excluded = {p.strip().lower() for p in exclude_phrases if p.strip()}
        model_router._SMALLTALK_PHRASES = orig_phrases - excluded
        print(f"Excluded smalltalk phrases in memory: {sorted(excluded)}")

    try:
        print("Router Evaluation (NOTE: ground-truth labels are the author's own judgement)")
        print(f"{'text':<48} | {'exp':<5} | {'got':<5} | {'score':>5} | reason")
        print("-" * 100)

        confusion = {
            ("local", "local"): 0,
            ("local", "cloud"): 0,
            ("cloud", "local"): 0,
            ("cloud", "cloud"): 0,
        }
        mismatches: list[tuple[str, str, str, int, str]] = []

        for item in cases:
            text = item["text"]
            expected = item["expected"]
            decision = router.decide(text)
            confusion[(expected, decision.route)] += 1
            if decision.route != expected:
                mismatches.append((text, expected, decision.route, decision.score, decision.reason))
            print(
                f"{text:<48.48} | {expected:<5} | {decision.route:<5} | "
                f"{decision.score:>5} | {decision.reason}"
            )

        total = len(cases)
        correct = confusion[("local", "local")] + confusion[("cloud", "cloud")]
        accuracy = (correct / total * 100.0) if total else 0.0

        print(f"\nAccuracy: {correct}/{total} ({accuracy:.1f}%)")
        print(
            "Confusion: "
            f"local->local={confusion[('local', 'local')]}, "
            f"local->cloud={confusion[('local', 'cloud')]}, "
            f"cloud->local={confusion[('cloud', 'local')]}, "
            f"cloud->cloud={confusion[('cloud', 'cloud')]}"
        )

        if mismatches:
            print("\nMismatches:")
            for text, expected, got, score, reason in mismatches:
                print(f" - {text!r}: expected={expected}, got={got}, score={score}, reason={reason}")
        else:
            print("\nMismatches: none")
    finally:
        model_router._SMALLTALK_PHRASES = orig_phrases

    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate ModelRouter.decide() on router_cases.json.")
    parser.add_argument(
        "--exclude-phrases",
        default="",
        help="Comma-separated smalltalk phrases to exclude at runtime for BEFORE-tuning evaluation.",
    )
    args = parser.parse_args()
    phrases = [p for p in args.exclude_phrases.split(",") if p.strip()] if args.exclude_phrases else []
    raise SystemExit(main(exclude_phrases=phrases))
