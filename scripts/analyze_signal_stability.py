"""Generate V16.17 signal stability and evidence qualification; research only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from scangrok.research.signal_stability import analyze_signal_stability


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Summarize V16.16 seed-run distributions and qualify evidence; research only."
    )
    parser.add_argument(
        "--input",
        default="output/regime-validation/selection-sensitivity.json",
    )
    parser.add_argument(
        "--output",
        default="output/regime-validation/signal-stability.json",
    )
    parser.add_argument("--minimum-full-period-samples", type=int, default=20)
    parser.add_argument("--minimum-reserved-test-samples", type=int, default=10)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.minimum_full_period_samples < 1 or args.minimum_reserved_test_samples < 1:
        raise ValueError("Minimum sample requirements must be positive integers.")

    source = Path(args.input)
    destination = Path(args.output)
    payload: dict[str, Any] = json.loads(source.read_text(encoding="utf-8"))
    result = analyze_signal_stability(
        payload,
        minimum_full_period_samples=args.minimum_full_period_samples,
        minimum_reserved_test_samples=args.minimum_reserved_test_samples,
    )
    result["source_report"] = str(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(result, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    print(f"V16.17 signal stability report: {destination}")
    print(
        "Research only; no model/threshold fitting, AI final filtering, signal "
        "changes, options P&L, or orders."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
