"""V16.16 research-only selection-sensitivity diagnostics.

Seeds one chronological non-overlapping run from every eligible signal. No model fitting, threshold tuning, signal changes, options
P&L estimates, or broker interactions occur here.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np


def _finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and np.isfinite(value)


def _summarize(rows: list[dict[str, Any]], horizon: str, bootstrap_samples: int, seed: int) -> dict[str, Any]:
    valid: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for row in rows:
        outcome = row.get("outcomes", {}).get(horizon, {})
        signed = outcome.get("directionally_signed_return_pct")
        if row.get("directional_signal") and _finite_number(signed):
            valid.append((row, outcome))

    returns = np.asarray([float(outcome["directionally_signed_return_pct"]) for _, outcome in valid], dtype=float)
    excess = [
        float(outcome["directionally_signed_excess_return_pct"])
        for _, outcome in valid
        if _finite_number(outcome.get("directionally_signed_excess_return_pct"))
    ]
    count = len(returns)
    if count == 0:
        return {
            "samples": 0,
            "mean_signed_return_pct": None,
            "median_signed_return_pct": None,
            "hit_rate_pct": None,
            "mean_directionally_signed_excess_pct": None,
            "mean_signed_return_bootstrap_95pct_ci": None,
            "hit_rate_bootstrap_95pct_ci": None,
            "selected_sessions": [],
        }

    if count >= 2 and bootstrap_samples > 0:
        rng = np.random.default_rng(seed)
        indices = rng.integers(0, count, size=(bootstrap_samples, count))
        sampled = returns[indices]
        mean_ci = np.percentile(np.mean(sampled, axis=1), [2.5, 97.5]).tolist()
        hit_ci = np.percentile(np.mean(sampled > 0, axis=1) * 100.0, [2.5, 97.5]).tolist()
    else:
        mean_ci = None
        hit_ci = None

    return {
        "samples": count,
        "mean_signed_return_pct": float(np.mean(returns)),
        "median_signed_return_pct": float(np.median(returns)),
        "hit_rate_pct": float(np.mean(returns > 0) * 100.0),
        "positive_samples": int(np.sum(returns > 0)),
        "negative_samples": int(np.sum(returns < 0)),
        "mean_directionally_signed_excess_pct": float(np.mean(excess)) if excess else None,
        "mean_signed_return_bootstrap_95pct_ci": [float(value) for value in mean_ci] if mean_ci is not None else None,
        "hit_rate_bootstrap_95pct_ci": [float(value) for value in hit_ci] if hit_ci is not None else None,
        "selected_sessions": [row["session"] for row, _ in valid],
    }


def _select_non_overlapping(
    rows: list[dict[str, Any]], horizon: int, start_offset: int | None = None
) -> tuple[list[dict[str, Any]], int]:
    """Seed with an eligible signal, then space later signals by the horizon."""
    if start_offset is None:
        start_offset = next(
            (position for position, row in enumerate(rows) if row.get("directional_signal")),
            None,
        )
        if start_offset is None:
            return [], 0
    if start_offset < 0 or start_offset >= len(rows):
        raise ValueError("start_offset must identify a row in the supplied window.")
    if not rows[start_offset].get("directional_signal"):
        raise ValueError("start_offset must identify an eligible signal.")
    selected: list[dict[str, Any]] = [rows[start_offset]]
    last_selected_position = start_offset
    for position in range(start_offset + 1, len(rows)):
        row = rows[position]
        if not row.get("directional_signal"):
            continue
        if position - last_selected_position >= horizon:
            selected.append(row)
            last_selected_position = position
    signal_count = sum(bool(row.get("directional_signal")) for row in rows)
    return selected, signal_count - len(selected)


def _partition_test_rows(rows: list[dict[str, Any]], max_horizon: int) -> list[dict[str, Any]]:
    boundary = int(len(rows) * 0.80)
    if boundary <= max_horizon or len(rows) - boundary < 1:
        return []
    # The final 20% is reported as a separate chronological holdout window.
    # No training-only metric is emitted from the pre-boundary rows here.
    return rows[boundary:]


def _metric_range(summaries: list[dict[str, Any]], field: str) -> dict[str, Any]:
    values = [summary[field] for summary in summaries if summary.get(field) is not None]
    if not values:
        return {"min": None, "max": None}
    return {"min": min(values), "max": max(values)}


def _offset_sensitivity(
    rows: list[dict[str, Any]],
    horizon: int,
    horizon_key: str,
    bootstrap_samples: int,
    seed: int,
) -> dict[str, Any]:
    runs: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    eligible_positions = [
        position for position, row in enumerate(rows)
        if row.get("directional_signal")
    ]
    for run_index, position in enumerate(eligible_positions):
        selected, skipped = _select_non_overlapping(rows, horizon, position)
        summary = _summarize(
            selected, horizon_key, bootstrap_samples, seed + run_index
        )
        summaries.append(summary)
        runs.append({
            "start_signal_position": position,
            "start_signal_session": rows[position]["session"],
            "non_overlapping": summary,
            "signals_excluded_to_remove_overlap": skipped,
        })

    mean_values = [
        value for value in (summary.get("mean_signed_return_pct") for summary in summaries)
        if value is not None
    ]
    excess_values = [
        value for value in (
            summary.get("mean_directionally_signed_excess_pct") for summary in summaries
        ) if value is not None
    ]

    def sign_changes(values: list[float]) -> dict[str, int]:
        positive = sum(value > 0 for value in values)
        negative = sum(value < 0 for value in values)
        zero = sum(value == 0 for value in values)
        return {
            "positive_runs": positive,
            "negative_runs": negative,
            "zero_runs": zero,
            "conclusion_changes_sign": positive > 0 and negative > 0,
        }

    return {
        "offset_count": len(runs),
        "starting_signal_count": len(eligible_positions),
        "runs": runs,
        "conclusion_sign_changes": {
            "mean_signed_return_pct": sign_changes(mean_values),
            "mean_directionally_signed_excess_pct": sign_changes(excess_values),
        },
        "ranges_across_offsets": {
            "samples": _metric_range(summaries, "samples"),
            "hit_rate_pct": _metric_range(summaries, "hit_rate_pct"),
            "mean_signed_return_pct": _metric_range(summaries, "mean_signed_return_pct"),
            "mean_directionally_signed_excess_pct": _metric_range(
                summaries, "mean_directionally_signed_excess_pct"
            ),
        },
    }


def analyze_non_overlapping_signal_quality(
    observations: Sequence[dict[str, Any]],
    *,
    horizons: Sequence[int],
    bootstrap_samples: int = 2000,
    random_seed: int = 1616,
) -> dict[str, Any]:
    """Compare overlapping outcomes and quantify non-overlap start sensitivity.

    The final 20% of decision sessions is reserved chronologically. Offset
    experiments are performed independently within the full-period and
    reserved-test windows; no test-window results are used to select an offset.
    Bootstrap intervals are descriptive, not proof of independence.
    """
    if not observations:
        raise ValueError("observations must not be empty.")
    if not horizons or any(isinstance(h, bool) or not isinstance(h, int) or h < 1 for h in horizons):
        raise ValueError("horizons must contain positive integer session counts.")
    if bootstrap_samples < 0:
        raise ValueError("bootstrap_samples must be non-negative.")

    rows = sorted(observations, key=lambda row: str(row.get("session", "")))
    sessions = [str(row.get("session", "")) for row in rows]
    if any(not session for session in sessions) or len(set(sessions)) != len(sessions):
        raise ValueError("observations require unique, non-empty session dates.")

    max_horizon = max(horizons)
    test_rows = _partition_test_rows(rows, max_horizon)
    results: dict[str, Any] = {}
    for horizon in sorted(set(horizons)):
        key = str(horizon)
        selected_all, skipped_all = _select_non_overlapping(rows, horizon)
        selected_test, skipped_test = (
            _select_non_overlapping(test_rows, horizon) if test_rows else ([], 0)
        )
        results[key] = {
            "all_periods": {
                "overlapping": _summarize(
                    [row for row in rows if row.get("directional_signal")],
                    key, bootstrap_samples, random_seed + horizon,
                ),
                "non_overlapping": _summarize(
                    selected_all, key, bootstrap_samples, random_seed + horizon,
                ),
                "signals_excluded_to_remove_overlap": skipped_all,
                "selection_sensitivity": _offset_sensitivity(
                    rows, horizon, key, bootstrap_samples, random_seed + 10_000 + horizon,
                ),
            },
            "reserved_test": {
                "decision_sessions": len(test_rows),
                "overlapping": _summarize(
                    [row for row in test_rows if row.get("directional_signal")],
                    key, bootstrap_samples, random_seed + 1000 + horizon,
                ),
                "non_overlapping": _summarize(
                    selected_test, key, bootstrap_samples, random_seed + 1000 + horizon,
                ),
                "signals_excluded_to_remove_overlap": skipped_test,
                "selection_sensitivity": (
                    _offset_sensitivity(
                        test_rows, horizon, key, bootstrap_samples,
                        random_seed + 20_000 + horizon,
                    )
                    if test_rows else {
                        "offset_count": 0,
                        "starting_signal_count": 0,
                        "runs": [],
                        "conclusion_sign_changes": {
                            "mean_signed_return_pct": {"positive_runs": 0, "negative_runs": 0, "zero_runs": 0, "conclusion_changes_sign": False},
                            "mean_directionally_signed_excess_pct": {"positive_runs": 0, "negative_runs": 0, "zero_runs": 0, "conclusion_changes_sign": False},
                        },
                        "ranges_across_offsets": {
                            "samples": {"min": None, "max": None},
                            "hit_rate_pct": {"min": None, "max": None},
                            "mean_signed_return_pct": {"min": None, "max": None},
                            "mean_directionally_signed_excess_pct": {"min": None, "max": None},
                        },
                    }
                ),
            },
        }

    return {
        "version": "V16.16",
        "method": "each_eligible_signal_seed_chronological_greedy_non_overlapping_sensitivity",
        "research_only": True,
        "model_fitted": False,
        "thresholds_fitted": False,
        "signal_rules_changed": False,
        "options_pnl_calculated": False,
        "orders_placed": False,
        "decision_sessions": len(rows),
        "first_decision_date": sessions[0],
        "last_decision_date": sessions[-1],
        "reserved_test_start": test_rows[0]["session"] if test_rows else None,
        "reserved_test_decision_sessions": len(test_rows),
        "non_overlap_rule": (
            "For each offset from 0 through horizon-1, start at that decision-session "
            "position, select the earliest eligible signal, then select the next signal "
            "at least horizon decision sessions later."
        ),
        "offset_interpretation": (
            "Each eligible signal is a sensitivity seed, not a candidate to optimize. "
            "Ranges describe dependence on the starting signal; do not select the "
            "best-performing offset."
        ),
        "bootstrap": {
            "method": "percentile bootstrap over selected observations",
            "samples": bootstrap_samples,
            "random_seed": random_seed,
            "interpretation": (
                "Descriptive intervals only. Non-overlapping windows reduce label "
                "overlap but do not remove market-regime dependence or guarantee "
                "independent observations."
            ),
        },
        "warnings": [
            "Offset ranges measure selection-start sensitivity, not a strategy parameter to optimize.",
            "Small non-overlapping samples can produce unstable estimates; inspect counts and intervals.",
            "The reserved test subset is reported separately and must not be used for tuning.",
            "The full-period summary includes both pre-boundary and reserved-test observations; use the separately reported reserved-test results for holdout interpretation.",
            "Underlying stock returns and SPY-relative excess are not options P&L; options liquidity, Greeks, fills, slippage, and fees are not modeled.",
        ],
        "horizons": results,
    }
