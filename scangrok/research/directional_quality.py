"""Research-only directional signal quality diagnostics.

This module audits already-generated regime decisions. It does not fit a model,
change thresholds, recommend trades, or interact with a broker.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np


def _wilson_interval(successes: int, samples: int, z: float = 1.959963984540054) -> list[float] | None:
    if samples == 0:
        return None
    p = successes / samples
    denominator = 1.0 + z * z / samples
    center = (p + z * z / (2.0 * samples)) / denominator
    margin = z * np.sqrt((p * (1.0 - p) / samples) + (z * z / (4.0 * samples * samples))) / denominator
    return [float(max(0.0, center - margin) * 100.0), float(min(1.0, center + margin) * 100.0)]


def _metrics(rows: list[dict[str, Any]], horizon: str) -> dict[str, Any]:
    outcomes = [
        row.get("outcomes", {}).get(horizon, {})
        for row in rows
    ]
    outcomes = [
        item for item in outcomes
        if isinstance(item.get("directionally_signed_return_pct"), (int, float))
        and np.isfinite(item["directionally_signed_return_pct"])
    ]
    returns = np.asarray(
        [float(item["directionally_signed_return_pct"]) for item in outcomes],
        dtype=float,
    )
    hits = sum(bool(item.get("directional_hit")) for item in outcomes)
    count = len(outcomes)
    buy_hold_returns = [
        float(item["stock_return_pct"])
        for item in (
            row.get("outcomes", {}).get(horizon, {}) for row in rows
        )
        if isinstance(item.get("stock_return_pct"), (int, float))
        and np.isfinite(item["stock_return_pct"])
    ]
    momentum_returns = [
        float(item["momentum_baseline_signed_return_pct"])
        for item in (
            row.get("outcomes", {}).get(horizon, {}) for row in rows
        )
        if isinstance(item.get("momentum_baseline_signed_return_pct"), (int, float))
        and np.isfinite(item["momentum_baseline_signed_return_pct"])
    ]
    return {
        "samples": count,
        "matched_buy_and_hold": {
            "samples": len(buy_hold_returns),
            "up_session_rate_pct": (
                float(np.mean(np.asarray(buy_hold_returns) > 0) * 100.0)
                if buy_hold_returns else None
            ),
            "mean_stock_return_pct": (
                float(np.mean(buy_hold_returns)) if buy_hold_returns else None
            ),
        },
        "matched_momentum": {
            "samples": len(momentum_returns),
            "hit_rate_pct": (
                float(np.mean(np.asarray(momentum_returns) > 0) * 100.0)
                if momentum_returns else None
            ),
            "mean_signed_return_pct": (
                float(np.mean(momentum_returns)) if momentum_returns else None
            ),
        },
        "hit_rate_pct": float(hits / count * 100.0) if count else None,
        "hit_rate_wilson_95pct_ci": _wilson_interval(hits, count),
        "mean_signed_return_pct": float(np.mean(returns)) if count else None,
        "median_signed_return_pct": float(np.median(returns)) if count else None,
        "return_std_dev_pct": float(np.std(returns, ddof=1)) if count > 1 else None,
        "positive_samples": int(np.sum(returns > 0)) if count else 0,
        "negative_samples": int(np.sum(returns < 0)) if count else 0,
    }


def _benchmark_metrics(rows: list[dict[str, Any]], horizon: str) -> dict[str, Any]:
    """Compare stock outcomes with SPY on identical decision dates."""
    fields = {
        "stock_return_pct": "stock",
        "spy_return_pct": "spy",
        "stock_minus_spy_return_pct": "stock_minus_spy",
        "directionally_signed_excess_return_pct": "directional_excess",
    }
    result: dict[str, Any] = {}
    for source_key, output_key in fields.items():
        values = [
            float(item[source_key])
            for item in (
                row.get("outcomes", {}).get(horizon, {}) for row in rows
            )
            if isinstance(item.get(source_key), (int, float))
            and np.isfinite(item[source_key])
        ]
        result[output_key] = {
            "samples": len(values),
            "mean_pct": float(np.mean(values)) if values else None,
            "median_pct": float(np.median(values)) if values else None,
            "positive_rate_pct": (
                float(np.mean(np.asarray(values) > 0) * 100.0) if values else None
            ),
        }
    return result


def _side_metrics(rows: list[dict[str, Any]], horizon: str) -> dict[str, Any]:
    return {
        side: _metrics(
            [row for row in rows if row.get("directional_signal_direction") == side],
            horizon,
        )
        for side in ("BULLISH", "BEARISH")
    }


def _vix_metrics(rows: list[dict[str, Any]], horizon: str) -> dict[str, Any]:
    regimes = sorted({str(row.get("vix_regime", "UNKNOWN")) for row in rows})
    return {
        regime: _metrics(
            [row for row in rows if str(row.get("vix_regime", "UNKNOWN")) == regime],
            horizon,
        )
        for regime in regimes
    }


def analyze_directional_signal_quality(
    observations: Sequence[dict[str, Any]],
    *,
    horizons: Sequence[int],
    train_fraction: float = 0.60,
    validation_fraction: float = 0.20,
    minimum_interpretive_samples: int = 30,
) -> dict[str, Any]:
    """Summarize directional outcomes with purged chronological partitions.

    Splits are based on every decision session, not just signal sessions. The
    final max-horizon decision rows before each split boundary are purged so
    forward outcome windows do not cross from one partition into the next.
    No thresholds or model parameters are fitted from any partition.
    """
    if not observations:
        raise ValueError("observations must not be empty.")
    if not horizons or any(
        isinstance(value, bool) or not isinstance(value, int) or value < 1
        for value in horizons
    ):
        raise ValueError("horizons must contain positive integer session counts.")
    if not 0.0 < train_fraction < 1.0:
        raise ValueError("train_fraction must be between 0 and 1.")
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between 0 and 1.")
    if train_fraction + validation_fraction >= 1.0:
        raise ValueError("train_fraction + validation_fraction must be below 1.")
    if minimum_interpretive_samples < 1:
        raise ValueError("minimum_interpretive_samples must be positive.")

    rows = sorted(observations, key=lambda row: str(row.get("session", "")))
    sessions = [str(row.get("session", "")) for row in rows]
    if any(not session for session in sessions) or len(set(sessions)) != len(sessions):
        raise ValueError("observations require unique, non-empty session dates.")

    count = len(rows)
    max_horizon = max(horizons)
    train_boundary = int(count * train_fraction)
    validation_boundary = int(count * (train_fraction + validation_fraction))
    if train_boundary <= max_horizon or validation_boundary - train_boundary <= max_horizon:
        raise ValueError("insufficient decision sessions for purged chronological splits.")

    # Purge rows immediately before each boundary because their forward labels
    # can include price observations from the following partition.
    partitions = {
        "train": rows[: max(0, train_boundary - max_horizon)],
        "validation": rows[train_boundary : max(0, validation_boundary - max_horizon)],
        "test": rows[validation_boundary:],
    }
    partition_bounds = {
        "train": {"start": sessions[0], "end": sessions[max(0, train_boundary - max_horizon) - 1]},
        "validation": {
            "start": sessions[train_boundary],
            "end": sessions[max(0, validation_boundary - max_horizon) - 1],
        },
        "test": {"start": sessions[validation_boundary], "end": sessions[-1]},
    }

    horizon_results: dict[str, Any] = {}
    for value in sorted(set(horizons)):
        key = str(value)
        split_results: dict[str, Any] = {}
        for name, partition_rows in partitions.items():
            signal_rows = [row for row in partition_rows if row.get("directional_signal")]
            metrics = _metrics(signal_rows, key)
            metrics["by_side"] = _side_metrics(signal_rows, key)
            metrics["benchmark_comparison"] = {
                "all_decision_sessions": _benchmark_metrics(partition_rows, key),
                "all_decision_sessions_by_stock_trend": {
                    regime: _benchmark_metrics(
                        [row for row in partition_rows
                         if str(row.get("stock_trend_regime", "UNKNOWN")) == regime],
                        key,
                    )
                    for regime in sorted({
                        str(row.get("stock_trend_regime", "UNKNOWN"))
                        for row in partition_rows
                    })
                },
                "matched_signal_dates": _benchmark_metrics(signal_rows, key),
                "matched_signal_dates_by_side": {
                    side: _benchmark_metrics(
                        [row for row in signal_rows
                         if row.get("directional_signal_direction") == side],
                        key,
                    )
                    for side in ("BULLISH", "BEARISH")
                },
                "matched_signal_dates_by_stock_trend": {
                    regime: _benchmark_metrics(
                        [row for row in signal_rows
                         if str(row.get("stock_trend_regime", "UNKNOWN")) == regime],
                        key,
                    )
                    for regime in sorted({
                        str(row.get("stock_trend_regime", "UNKNOWN"))
                        for row in signal_rows
                    })
                },
            }
            split_results[name] = metrics
        all_signal_rows = [row for row in rows if row.get("directional_signal")]
        trend_regimes = sorted({
            str(row.get("stock_trend_regime", "UNKNOWN"))
            for row in all_signal_rows
        })
        benchmark_by_side = {
            side: _benchmark_metrics(
                [row for row in all_signal_rows
                 if row.get("directional_signal_direction") == side],
                key,
            )
            for side in ("BULLISH", "BEARISH")
        }
        benchmark_by_trend = {
            regime: _benchmark_metrics(
                [row for row in all_signal_rows
                 if str(row.get("stock_trend_regime", "UNKNOWN")) == regime],
                key,
            )
            for regime in trend_regimes
        }
        horizon_results[key] = {
            "all_periods": _metrics(all_signal_rows, key),
            "all_periods_by_side": _side_metrics(all_signal_rows, key),
            "all_periods_by_vix_regime": _vix_metrics(all_signal_rows, key),
            "benchmark_comparison": {
                "all_decision_sessions": _benchmark_metrics(rows, key),
                "all_decision_sessions_by_stock_trend": {
                    regime: _benchmark_metrics(
                        [row for row in rows
                         if str(row.get("stock_trend_regime", "UNKNOWN")) == regime],
                        key,
                    )
                    for regime in sorted({
                        str(row.get("stock_trend_regime", "UNKNOWN"))
                        for row in rows
                    })
                },
                "matched_signal_dates": _benchmark_metrics(all_signal_rows, key),
                "matched_signal_dates_by_side": benchmark_by_side,
                "matched_signal_dates_by_stock_trend": benchmark_by_trend,
                "interpretation": (
                    "Directional excess is the signal-side-signed stock return "
                    "minus SPY return on the same dates. Positive values indicate "
                    "the called direction outperformed SPY, not necessarily a "
                    "profitable options strategy. This arithmetic excess is not "
                    "beta-adjusted alpha."
                ),
            },
            "chronological_partitions": split_results,
        }

    warnings = []
    for name, partition_rows in partitions.items():
        sample_count = sum(bool(row.get("directional_signal")) for row in partition_rows)
        if sample_count < minimum_interpretive_samples:
            warnings.append(
                f"{name} has only {sample_count} directional signals; "
                f"below the {minimum_interpretive_samples}-sample interpretive guideline."
            )

    return {
        "method": "descriptive_directional_quality_with_purged_chronological_splits",
        "research_only": True,
        "model_fitted": False,
        "thresholds_fitted": False,
        "orders_placed": False,
        "decision_sessions": count,
        "directional_signal_samples": sum(bool(row.get("directional_signal")) for row in rows),
        "maximum_forward_horizon_sessions": max_horizon,
        "split_fractions": {
            "train": train_fraction,
            "validation": validation_fraction,
            "test": 1.0 - train_fraction - validation_fraction,
        },
        "purged_decision_sessions_per_boundary": max_horizon,
        "partition_bounds": partition_bounds,
        "partition_decision_sessions": {
            name: len(partition_rows) for name, partition_rows in partitions.items()
        },
        "warnings": warnings,
        "interpretation": (
            "Descriptive evaluation only. The chronological test partition is "
            "reserved for final reporting; no model or threshold is trained. "
            "SPY comparisons use the same decision dates; all-session baselines "
            "use every eligible decision session. Directional excess is not "
            "options P&L. Wilson intervals do not account for overlapping "
            "market-observation dependence."
        ),
        "horizons": horizon_results,
    }
