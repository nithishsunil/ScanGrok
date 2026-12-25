"""Generate V16.18 evidence-depth and regime-robustness diagnostics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from scangrok.research.evidence_depth import analyze_evidence_depth


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Join walk-forward regime labels to V16.16/V16.17 evidence; research only."
    )
    parser.add_argument(
        "--walk-forward",
        default="output/regime-validation/regime-walk-forward.json",
    )
    parser.add_argument(
        "--selection-sensitivity",
        default="output/regime-validation/selection-sensitivity.json",
    )
    parser.add_argument(
        "--signal-stability",
        default="output/regime-validation/signal-stability.json",
    )
    parser.add_argument(
        "--output",
        default="output/regime-validation/evidence-depth-robustness.json",
    )
    parser.add_argument("--minimum-regime-samples-full-period", type=int, default=10)
    parser.add_argument("--minimum-regime-samples-reserved-test", type=int, default=5)
    return parser


def _load(path: str) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object in {path}.")
    return payload


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    result = analyze_evidence_depth(
        _load(args.walk_forward),
        _load(args.selection_sensitivity),
        _load(args.signal_stability),
        minimum_regime_samples_full_period=args.minimum_regime_samples_full_period,
        minimum_regime_samples_reserved_test=args.minimum_regime_samples_reserved_test,
    )
    result["source_reports"] = {
        "walk_forward": args.walk_forward,
        "selection_sensitivity": args.selection_sensitivity,
        "signal_stability": args.signal_stability,
    }
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(result, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    print(f"V16.18 evidence-depth and robustness report: {destination}")
    print(
        "Research only; no model/threshold fitting, AI final filtering, signal "
        "changes, options P&L, or orders."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
