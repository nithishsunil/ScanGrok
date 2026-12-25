"""V16.18 research-only evidence depth and regime robustness diagnostics.

Joins V16.14 walk-forward observations with V16.16 selected-session runs and
V16.17 evidence classifications. No signals, thresholds, models, or orders
are changed.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping
from typing import Any

import numpy as np


REGIME_DIMENSIONS = (
    "stock_trend_regime",
    "spy_regime",
    "vix_regime",
    "directional_signal_direction",
)


def _finite(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and bool(np.isfinite(value))
    )


def _distribution(values: list[float]) -> dict[str, Any]:
    if not values:
        return {
            "count": 0, "min": None, "p10": None, "median": None,
            "p90": None, "max": None,
        }
    p10, median, p90 = np.percentile(np.asarray(values, dtype=float), [10, 50, 90])
    return {
        "count": len(values),
        "min": float(min(values)),
        "p10": float(p10),
        "median": float(median),
        "p90": float(p90),
        "max": float(max(values)),
    }


def _coverage(observations: list[dict[str, Any]]) -> dict[str, Any]:
    counts: dict[str, dict[str, int]] = {}
    for dimension in REGIME_DIMENSIONS:
        counts[dimension] = dict(sorted(Counter(
            str(row.get(dimension) or "UNKNOWN") for row in observations
        ).items()))
    counts["policy_status"] = dict(sorted(Counter(
        str(row.get("policy_status") or "UNKNOWN") for row in observations
    ).items()))
    counts["directional_signal"] = {
        "true": sum(bool(row.get("directional_signal")) for row in observations),
        "false": sum(not bool(row.get("directional_signal")) for row in observations),
    }
    return counts


def _summarize_rows(
    rows: list[dict[str, Any]],
    horizon: str,
) -> dict[str, Any]:
    valid: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for row in rows:
        outcome = row.get("outcomes", {}).get(horizon, {})
        if (
            row.get("directional_signal") is True
            and _finite(outcome.get("directionally_signed_return_pct"))
            and _finite(outcome.get("directionally_signed_excess_return_pct"))
        ):
            valid.append((row, outcome))
    returns = [float(outcome["directionally_signed_return_pct"]) for _, outcome in valid]
    excess = [float(outcome["directionally_signed_excess_return_pct"]) for _, outcome in valid]
    return {
        "samples": len(valid),
        "positive_return_samples": sum(value > 0 for value in returns),
        "negative_return_samples": sum(value < 0 for value in returns),
        "hit_rate_pct": float(np.mean(np.asarray(returns) > 0) * 100.0) if returns else None,
        "mean_signed_return_pct": float(np.mean(returns)) if returns else None,
        "mean_directionally_signed_excess_pct": float(np.mean(excess)) if excess else None,
    }


def _selected_rows(
    selected_sessions: Any,
    observations_by_session: Mapping[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    if not isinstance(selected_sessions, list):
        return []
    return [
        observations_by_session[session]
        for session in selected_sessions
        if isinstance(session, str) and session in observations_by_session
    ]


def _grouped_metrics(
    rows: list[dict[str, Any]],
    horizon: str,
    dimension: str,
) -> dict[str, dict[str, Any]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row.get("directional_signal") is not True:
            continue
        label = str(row.get(dimension) or "UNKNOWN")
        groups[label].append(row)
    return {
        label: _summarize_rows(group, horizon)
        for label, group in sorted(groups.items())
    }


def _seed_group_distributions(
    runs: list[dict[str, Any]],
    observations_by_session: Mapping[str, dict[str, Any]],
    horizon: str,
    dimension: str,
) -> dict[str, Any]:
    per_regime: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    seen_regimes: set[str] = set()
    for run in runs:
        summary = run.get("non_overlapping", {})
        rows = _selected_rows(summary.get("selected_sessions"), observations_by_session)
        grouped = _grouped_metrics(rows, horizon, dimension)
        seen_regimes.update(grouped)
        for regime, metrics in grouped.items():
            for metric in (
                "samples",
                "hit_rate_pct",
                "mean_signed_return_pct",
                "mean_directionally_signed_excess_pct",
            ):
                value = metrics.get(metric)
                if _finite(value):
                    per_regime[regime][metric].append(float(value))
    output: dict[str, Any] = {}
    for regime in sorted(seen_regimes):
        output[regime] = {
            metric: _distribution(values)
            for metric, values in per_regime[regime].items()
        }
        for metric in (
            "samples",
            "hit_rate_pct",
            "mean_signed_return_pct",
            "mean_directionally_signed_excess_pct",
        ):
            output[regime].setdefault(metric, _distribution([]))
    return output


def _regime_robustness(
    baseline: dict[str, Any],
    seed_distributions: Mapping[str, Any],
    *,
    minimum_regime_samples: int,
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for regime in sorted(set(baseline) | set(seed_distributions)):
        metrics = baseline.get(regime, {
            "samples": 0,
            "hit_rate_pct": None,
            "mean_signed_return_pct": None,
            "mean_directionally_signed_excess_pct": None,
        })
        seed_metrics = seed_distributions.get(regime, {})
        sample_median = seed_metrics.get("samples", {}).get("median")
        baseline_samples = int(metrics.get("samples") or 0)
        sufficient = (
            baseline_samples >= minimum_regime_samples
            and _finite(sample_median)
            and float(sample_median) >= minimum_regime_samples
        )
        return_dist = seed_metrics.get("mean_signed_return_pct", {})
        excess_dist = seed_metrics.get("mean_directionally_signed_excess_pct", {})
        return_min, return_max = return_dist.get("min"), return_dist.get("max")
        excess_min, excess_max = excess_dist.get("min"), excess_dist.get("max")
        return_crosses = (
            _finite(return_min) and _finite(return_max)
            and float(return_min) <= 0 <= float(return_max)
        )
        excess_crosses = (
            _finite(excess_min) and _finite(excess_max)
            and float(excess_min) <= 0 <= float(excess_max)
        )
        if not sufficient:
            status = "INSUFFICIENT_REGIME_DEPTH"
        elif return_crosses or excess_crosses:
            status = "REGIME_SELECTION_SENSITIVE"
        elif (
            _finite(metrics.get("mean_signed_return_pct"))
            and _finite(metrics.get("mean_directionally_signed_excess_pct"))
            and float(metrics["mean_signed_return_pct"]) > 0
            and float(metrics["mean_directionally_signed_excess_pct"]) > 0
        ):
            status = "POSITIVE_DESCRIPTIVE_PATTERN"
        elif (
            _finite(metrics.get("mean_signed_return_pct"))
            and _finite(metrics.get("mean_directionally_signed_excess_pct"))
            and float(metrics["mean_signed_return_pct"]) < 0
            and float(metrics["mean_directionally_signed_excess_pct"]) < 0
        ):
            status = "NEGATIVE_DESCRIPTIVE_PATTERN"
        else:
            status = "MIXED_OR_INCOMPLETE"
        result[regime] = {
            "status": status,
            "baseline": metrics,
            "seed_run_distributions": seed_metrics,
            "minimum_regime_samples": minimum_regime_samples,
            "median_seed_run_samples": sample_median,
            "sufficient_regime_depth": bool(sufficient),
            "return_range_crosses_zero": bool(return_crosses),
            "excess_range_crosses_zero": bool(excess_crosses),
            "promotion_eligible": False,
        }
    return result


def _analyze_window(
    source_window: Mapping[str, Any],
    observations_by_session: Mapping[str, dict[str, Any]],
    horizon: str,
    *,
    minimum_regime_samples: int,
) -> dict[str, Any]:
    baseline_summary = source_window.get("non_overlapping", {})
    sensitivity = source_window.get("selection_sensitivity", {})
    baseline_rows = _selected_rows(
        baseline_summary.get("selected_sessions"), observations_by_session
    )
    runs = sensitivity.get("runs", [])
    if not isinstance(runs, list):
        runs = []

    grouped: dict[str, Any] = {}
    for dimension in REGIME_DIMENSIONS:
        baseline_metrics = _grouped_metrics(baseline_rows, horizon, dimension)
        seed_metrics = _seed_group_distributions(
            runs, observations_by_session, horizon, dimension
        )
        grouped[dimension] = {
            "regimes": _regime_robustness(
                baseline_metrics,
                seed_metrics,
                minimum_regime_samples=minimum_regime_samples,
            ),
            "regime_count": len(baseline_metrics),
        }

    selected = baseline_summary.get("selected_sessions", [])
    mapped = len(baseline_rows)
    return {
        "baseline_selected_sessions": len(selected) if isinstance(selected, list) else 0,
        "baseline_sessions_matched_to_source": mapped,
        "baseline_session_match_pct": (
            float(mapped / len(selected) * 100.0) if isinstance(selected, list) and selected else None
        ),
        "seed_run_count": len(runs),
        "regime_analysis": grouped,
        "source_coverage_warning": (
            "Some selected sessions could not be matched to the walk-forward source."
            if isinstance(selected, list) and mapped != len(selected)
            else None
        ),
    }


def analyze_evidence_depth(
    walk_forward: Mapping[str, Any],
    selection_sensitivity: Mapping[str, Any],
    signal_stability: Mapping[str, Any],
    *,
    minimum_regime_samples_full_period: int = 10,
    minimum_regime_samples_reserved_test: int = 5,
) -> dict[str, Any]:
    """Join historical observations to non-overlapping samples for regime diagnostics."""
    if walk_forward.get("version") != "V16.14":
        raise ValueError("Walk-forward input must be a V16.14 report.")
    if selection_sensitivity.get("version") != "V16.16":
        raise ValueError("Selection input must be a V16.16 report.")
    if signal_stability.get("version") != "V16.17":
        raise ValueError("Evidence input must be a V16.17 report.")
    for label, report in (
        ("walk-forward", walk_forward),
        ("selection-sensitivity", selection_sensitivity),
    ):
        if report.get("research_only") is not True or report.get("orders_placed") is not False:
            raise ValueError(f"{label} report must be research-only and confirm no orders.")
    if signal_stability.get("research_only") is not True or signal_stability.get("orders_placed") is not False:
        raise ValueError("Signal-stability report must be research-only and confirm no orders.")
    if minimum_regime_samples_full_period < 1 or minimum_regime_samples_reserved_test < 1:
        raise ValueError("Minimum regime sample requirements must be positive.")

    tickers = sorted(
        set(walk_forward.get("results", {}))
        & set(selection_sensitivity.get("results", {}))
        & set(signal_stability.get("results", {}))
    )
    if not tickers:
        raise ValueError("Input reports have no common ticker results.")

    results: dict[str, Any] = {}
    for ticker in tickers:
        source = walk_forward["results"][ticker]
        observations = source.get("observations", [])
        if not isinstance(observations, list) or not observations:
            raise ValueError(f"{ticker} walk-forward report has no observations.")
        observations_by_session = {
            str(row["session"]): row
            for row in observations
            if isinstance(row, dict) and isinstance(row.get("session"), str)
        }
        if len(observations_by_session) != len(observations):
            raise ValueError(f"{ticker} observations contain invalid or duplicate sessions.")
        coverage = _coverage(observations)
        horizon_results: dict[str, Any] = {}
        selection_horizons = selection_sensitivity["results"][ticker].get("horizons", {})
        stability_horizons = signal_stability["results"][ticker].get("horizons", {})
        for horizon, source_horizon in selection_horizons.items():
            if horizon not in stability_horizons:
                continue
            full = source_horizon.get("all_periods", {})
            test = source_horizon.get("reserved_test", {})
            full_result = _analyze_window(
                full, observations_by_session, str(horizon),
                minimum_regime_samples=minimum_regime_samples_full_period,
            )
            test_result = _analyze_window(
                test, observations_by_session, str(horizon),
                minimum_regime_samples=minimum_regime_samples_reserved_test,
            )
            stability = stability_horizons[horizon]
            full_result["v16_17_qualification"] = stability.get("all_periods", {}).get("qualification", {})
            test_result["v16_17_qualification"] = stability.get("reserved_test", {}).get("qualification", {})
            horizon_results[str(horizon)] = {
                "all_periods": full_result,
                "reserved_test": test_result,
            }
        results[ticker] = {
            "history": {
                "decision_sessions": len(observations),
                "first_decision_date": observations[0].get("session"),
                "last_decision_date": observations[-1].get("session"),
                "history_period": source.get("history_period"),
            },
            "decision_regime_coverage": coverage,
            "horizons": horizon_results,
        }

    return {
        "version": "V16.18",
        "method": "walk_forward_regime_coverage_joined_to_non_overlapping_selected_sessions",
        "research_only": True,
        "source_versions": {
            "walk_forward": "V16.14",
            "selection_sensitivity": "V16.16",
            "signal_stability": "V16.17",
        },
        "minimum_regime_samples_full_period": minimum_regime_samples_full_period,
        "minimum_regime_samples_reserved_test": minimum_regime_samples_reserved_test,
        "model_fitted": False,
        "thresholds_fitted": False,
        "signal_rules_changed": False,
        "ai_final_filter_used": False,
        "options_pnl_calculated": False,
        "orders_placed": False,
        "interpretation_warnings": [
            "Regime breakdowns are descriptive and use the fixed regime labels emitted by the V16.14 walk-forward validator.",
            "Seed runs overlap in their selected observations; their distributions are sensitivity diagnostics, not independent replications.",
            "Regime sample floors are evidence-depth screens, not optimized statistical cutoffs.",
            "A positive descriptive regime pattern is not proof of predictive edge or options profitability.",
            "Reserved-test regime results remain separate and must not be used to tune thresholds.",
            "This report does not promote a ticker, horizon, regime, or signal to trading eligibility.",
            "Underlying-stock outcomes omit option Greeks, liquidity, bid/ask spreads, fills, slippage, fees, and portfolio risk.",
        ],
        "results": results,
    }
