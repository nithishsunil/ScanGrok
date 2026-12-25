"""Create V16.13 directional quality diagnostics from a V16.12 report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from scangrok.research.directional_quality import analyze_directional_signal_quality


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Analyze directional signal quality; research only, no orders."
    )
    parser.add_argument(
        "--input",
        default="output/regime-validation/regime-walk-forward.json",
    )
    parser.add_argument(
        "--output",
        default="output/regime-validation/directional-quality.json",
    )
    parser.add_argument("--train-fraction", type=float, default=0.60)
    parser.add_argument("--validation-fraction", type=float, default=0.20)
    parser.add_argument("--minimum-samples", type=int, default=30)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    source = Path(args.input)
    destination = Path(args.output)
    payload: dict[str, Any] = json.loads(source.read_text(encoding="utf-8"))
    if payload.get("research_only") is not True:
        raise ValueError("Input report must explicitly be research_only.")
    if payload.get("orders_placed") is not False:
        raise ValueError("Input report must explicitly confirm orders_placed=false.")

    results = {}
    for ticker, ticker_result in payload.get("results", {}).items():
        if not isinstance(ticker_result, dict):
            continue
        observations = ticker_result.get("observations")
        if not isinstance(observations, list):
            raise ValueError(f"{ticker} report is missing observations.")
        results[ticker] = analyze_directional_signal_quality(
            observations,
            horizons=payload.get("horizons", (5, 10, 20)),
            train_fraction=args.train_fraction,
            validation_fraction=args.validation_fraction,
            minimum_interpretive_samples=args.minimum_samples,
        )

    output = {
        "research_only": True,
        "orders_placed": False,
        "source_report": str(source),
        "provider": payload.get("provider"),
        "benchmark": payload.get("benchmark"),
        "period": payload.get("period"),
        "horizons": payload.get("horizons", [5, 10, 20]),
        "results": results,
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(output, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    print(f"Directional quality report: {destination}")
    print("Research only; no thresholds fitted and no orders placed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
