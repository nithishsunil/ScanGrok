"""Generate V16.15 non-overlapping directional diagnostics; research only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from scangrok.research.non_overlapping_diagnostics import (
    analyze_non_overlapping_signal_quality,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compare overlapping and non-overlapping directional outcomes; research only."
    )
    parser.add_argument(
        "--input",
        default="output/regime-validation/regime-walk-forward.json",
    )
    parser.add_argument(
        "--output",
        default="output/regime-validation/non-overlapping-diagnostics.json",
    )
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--random-seed", type=int, default=1615)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.bootstrap_samples < 0:
        raise ValueError("--bootstrap-samples must be non-negative.")
    source = Path(args.input)
    destination = Path(args.output)
    payload: dict[str, Any] = json.loads(source.read_text(encoding="utf-8"))
    if payload.get("research_only") is not True:
        raise ValueError("Input report must explicitly be research_only.")
    if payload.get("orders_placed") is not False:
        raise ValueError("Input report must explicitly confirm orders_placed=false.")

    horizons = payload.get("horizons", (5, 10, 20))
    results: dict[str, Any] = {}
    for ticker, ticker_result in payload.get("results", {}).items():
        if not isinstance(ticker_result, dict):
            continue
        observations = ticker_result.get("observations")
        if not isinstance(observations, list):
            raise ValueError(f"{ticker} report is missing observations.")
        for row in observations:
            if "directional_signal" not in row or "session" not in row:
                raise ValueError(f"{ticker} observations require session and directional_signal.")
            for horizon in horizons:
                outcome = row.get("outcomes", {}).get(str(horizon), {})
                if row.get("directional_signal") and "directionally_signed_return_pct" not in outcome:
                    raise ValueError(
                        f"{ticker} signal observation is missing signed outcome for horizon {horizon}."
                    )
        results[ticker] = analyze_non_overlapping_signal_quality(
            observations,
            horizons=horizons,
            bootstrap_samples=args.bootstrap_samples,
            random_seed=args.random_seed,
        )

    if not results:
        raise ValueError("Input report contains no ticker observations.")

    output = {
        "version": "V16.15",
        "research_only": True,
        "orders_placed": False,
        "source_report": str(source),
        "provider": payload.get("provider"),
        "benchmark": payload.get("benchmark"),
        "period": payload.get("period"),
        "horizons": horizons,
        "results": results,
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(output, indent=2, allow_nan=False), encoding="utf-8")
    print(f"V16.15 non-overlapping diagnostics: {destination}")
    print("Research only; no model/threshold fitting, signal changes, options P&L, or orders.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
