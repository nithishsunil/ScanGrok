"""Generate V16.19 evidence lineage and population reconciliation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from scangrok.research.evidence_lineage import reconcile_evidence_lineage


def _load(path: str) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object in {path}.")
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Reconcile V16.14-V16.18 source lineage and selected populations."
    )
    parser.add_argument("--walk-forward", default="output/regime-validation/regime-walk-forward.json")
    parser.add_argument("--selection-sensitivity", default="output/regime-validation/selection-sensitivity.json")
    parser.add_argument("--signal-stability", default="output/regime-validation/signal-stability.json")
    parser.add_argument("--evidence-depth", default="output/regime-validation/evidence-depth-robustness.json")
    parser.add_argument("--output", default="output/regime-validation/evidence-lineage-reconciliation.json")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    result = reconcile_evidence_lineage(
        _load(args.walk_forward),
        _load(args.selection_sensitivity),
        _load(args.signal_stability),
        _load(args.evidence_depth),
    )
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(f"V16.19 evidence lineage reconciliation: {destination}")
    print(f"Status: {result['summary']['status']}")
    print("Research only; no model/threshold fitting, AI final filtering, signal changes, options P&L, or orders.")
    return 0 if result["summary"]["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
