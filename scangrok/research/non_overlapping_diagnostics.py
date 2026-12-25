"""V16.15 research-only diagnostics for overlapping forward-return labels.

Selects a deterministic, chronological subset of directional signals whose
forward outcome windows do not overlap. No model fitting, threshold tuning,
signal changes, options P&L estimates, or broker interactions occur here.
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


def _select_non_overlapping(rows: list[dict[str, Any]], horizon: int) -> tuple[list[dict[str, Any]], int]:
    """Greedily keep earliest signals at least horizon decision sessions apart."""
    selected: list[dict[str, Any]] = []
    last_selected_position = -horizon
    for position, row in enumerate(rows):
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
    # Purge the final max-horizon decision rows before the reserved test window.
    return rows[boundary:]


def analyze_non_overlapping_signal_quality(
    observations: Sequence[dict[str, Any]],
    *,
    horizons: Sequence[int],
    bootstrap_samples: int = 2000,
    random_seed: int = 1615,
) -> dict[str, Any]:
    """Compare ordinary overlapping signal observations with non-overlap samples.

    The final 20% of decision sessions is treated as a reserved chronological
    test window. Earlier rows are not used to tune any selection parameters.
    The greedy selector is fixed and deterministic; bootstrap intervals are
    descriptive and do not establish independence beyond the non-overlap rule.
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
        selected_test, skipped_test = _select_non_overlapping(test_rows, horizon)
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
            },
        }

    return {
        "version": "V16.15",
        "method": "chronological_greedy_non_overlapping_forward_outcome_diagnostics",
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
        "non_overlap_rule": "After selecting a signal, skip the next horizon-1 decision sessions; select the next eligible signal at least horizon sessions later.",
        "bootstrap": {
            "method": "percentile bootstrap over selected observations",
            "samples": bootstrap_samples,
            "random_seed": random_seed,
            "interpretation": "Descriptive intervals only. Non-overlapping windows reduce label overlap but do not remove market-regime dependence or guarantee independent observations.",
        },
        "warnings": [
            "Small non-overlapping samples can produce unstable estimates; inspect sample counts and intervals.",
            "The reserved test subset is reported separately and must not be used for tuning.",
            "Underlying stock returns and SPY-relative excess are not options P&L; options liquidity, Greeks, fills, slippage, and fees are not modeled.",
        ],
        "horizons": results,
    }
