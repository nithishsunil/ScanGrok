"""V16.17 research-only signal stability and evidence qualification.

Consumes V16.16 selection-sensitivity output. This module summarizes the
distribution across chronological seed runs and applies explicit evidence
floors. It never selects a best seed, fits parameters, changes signals, or
interacts with a broker.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np


METRICS = (
    "samples",
    "hit_rate_pct",
    "mean_signed_return_pct",
    "mean_directionally_signed_excess_pct",
)


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and np.isfinite(value)


def _distribution(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {
            "count": 0, "min": None, "p10": None, "p25": None,
            "median": None, "p75": None, "p90": None, "max": None,
        }
    percentiles = np.percentile(np.asarray(values, dtype=float), [10, 25, 50, 75, 90])
    return {
        "count": len(values),
        "min": float(min(values)),
        "p10": float(percentiles[0]),
        "p25": float(percentiles[1]),
        "median": float(percentiles[2]),
        "p75": float(percentiles[3]),
        "p90": float(percentiles[4]),
        "max": float(max(values)),
    }


def _metric_distributions(runs: list[dict[str, Any]]) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for metric in METRICS:
        values = [
            float(run[metric])
            for run in runs
            if _finite(run.get(metric))
        ]
        output[metric] = _distribution(values)
    return output


def _ci_diagnostics(runs: list[dict[str, Any]], baseline: Mapping[str, Any]) -> dict[str, Any]:
    field = "mean_signed_return_bootstrap_95pct_ci"
    baseline_ci = baseline.get(field)
    valid = [
        run[field] for run in runs
        if isinstance(run.get(field), list)
        and len(run[field]) == 2
        and all(_finite(value) for value in run[field])
    ]
    crossing = sum(float(ci[0]) <= 0 <= float(ci[1]) for ci in valid)
    widths = [float(ci[1]) - float(ci[0]) for ci in valid]
    baseline_width = (
        float(baseline_ci[1]) - float(baseline_ci[0])
        if isinstance(baseline_ci, list)
        and len(baseline_ci) == 2
        and all(_finite(value) for value in baseline_ci)
        else None
    )
    return {
        "baseline_95pct_ci": baseline_ci if isinstance(baseline_ci, list) else None,
        "baseline_ci_includes_zero": (
            bool(float(baseline_ci[0]) <= 0 <= float(baseline_ci[1]))
            if isinstance(baseline_ci, list)
            and len(baseline_ci) == 2
            and all(_finite(value) for value in baseline_ci)
            else None
        ),
        "seed_runs_with_ci": len(valid),
        "seed_runs_ci_includes_zero": crossing,
        "seed_runs_ci_includes_zero_pct": (
            float(crossing / len(valid) * 100.0) if valid else None
        ),
        "baseline_ci_width_pct_points": baseline_width,
        "median_seed_run_ci_width_pct_points": (
            float(np.median(widths)) if widths else None
        ),
        "interpretation": (
            "Descriptive bootstrap diagnostics only; seed runs overlap in their "
            "underlying observations and are not independent replications."
        ),
    }


def _qualify(
    baseline: Mapping[str, Any],
    sensitivity: Mapping[str, Any],
    *,
    minimum_samples: int,
    uncertainty: Mapping[str, Any],
) -> dict[str, Any]:
    runs = [
        run.get("non_overlapping", {})
        for run in sensitivity.get("runs", [])
        if isinstance(run, dict) and isinstance(run.get("non_overlapping"), dict)
    ]
    sample_distribution = _distribution([
        float(run["samples"]) for run in runs if _finite(run.get("samples"))
    ])
    baseline_samples = int(baseline.get("samples") or 0)
    median_seed_samples = sample_distribution["median"] or 0
    evidence_sufficient = (
        baseline_samples >= minimum_samples
        and median_seed_samples >= minimum_samples
    )

    ranges = sensitivity.get("ranges_across_offsets", {})
    sign_changes = sensitivity.get("conclusion_sign_changes", {})
    return_range = ranges.get("mean_signed_return_pct", {})
    excess_range = ranges.get("mean_directionally_signed_excess_pct", {})
    return_crosses_zero = (
        _finite(return_range.get("min"))
        and _finite(return_range.get("max"))
        and float(return_range["min"]) <= 0 <= float(return_range["max"])
    )
    excess_crosses_zero = (
        _finite(excess_range.get("min"))
        and _finite(excess_range.get("max"))
        and float(excess_range["min"]) <= 0 <= float(excess_range["max"])
    )
    return_sign_changes = bool(
        sign_changes.get("mean_signed_return_pct", {}).get("conclusion_changes_sign")
    )
    excess_sign_changes = bool(
        sign_changes.get("mean_directionally_signed_excess_pct", {}).get("conclusion_changes_sign")
    )

    baseline_return = baseline.get("mean_signed_return_pct")
    baseline_excess = baseline.get("mean_directionally_signed_excess_pct")
    ci_share = uncertainty.get("seed_runs_ci_includes_zero_pct")
    wide_uncertainty = (
        uncertainty.get("baseline_ci_includes_zero") is True
        or (_finite(ci_share) and float(ci_share) >= 50.0)
    )
    if not evidence_sufficient:
        status = "INSUFFICIENT_EVIDENCE"
        reason = "Baseline or median seed-run sample count is below the configured minimum."
    elif return_sign_changes or excess_sign_changes or return_crosses_zero or excess_crosses_zero:
        status = "SELECTION_SENSITIVE"
        reason = "At least one primary mean changes sign or its seed-run range crosses zero."
    elif not (_finite(baseline_return) and _finite(baseline_excess)):
        status = "INCOMPLETE_METRICS"
        reason = "Directional return or benchmark-relative excess is unavailable."
    elif wide_uncertainty:
        status = "WIDE_UNCERTAINTY"
        reason = "The baseline 95% bootstrap interval or at least half of available seed-run intervals include zero."
    elif float(baseline_return) > 0 and float(baseline_excess) > 0:
        status = "CONSISTENT_POSITIVE"
        reason = "Both baseline directional return and benchmark-relative excess are positive across seed starts, with no zero-crossing uncertainty flag."
    elif float(baseline_return) < 0 and float(baseline_excess) < 0:
        status = "CONSISTENT_NEGATIVE"
        reason = "Both baseline directional return and benchmark-relative excess are negative across seed starts, with no zero-crossing uncertainty flag."
    else:
        status = "MIXED_DIRECTIONAL_EVIDENCE"
        reason = "Directional return and benchmark-relative excess do not support the same conclusion."

    return {
        "status": status,
        "evidence_qualified": status in {"CONSISTENT_POSITIVE", "CONSISTENT_NEGATIVE"},
        "qualified_for_promotion": status == "CONSISTENT_POSITIVE",
        "wide_uncertainty": bool(wide_uncertainty),
        "reason": reason,
        "minimum_samples_required": minimum_samples,
        "baseline_samples": baseline_samples,
        "median_seed_run_samples": median_seed_samples,
        "evidence_sufficient": evidence_sufficient,
        "return_sign_changes_across_seeds": return_sign_changes,
        "excess_sign_changes_across_seeds": excess_sign_changes,
        "return_range_crosses_zero": bool(return_crosses_zero),
        "excess_range_crosses_zero": bool(excess_crosses_zero),
    }


def _analyze_window(
    window: Mapping[str, Any],
    *,
    minimum_samples: int,
) -> dict[str, Any]:
    baseline = window.get("non_overlapping", {})
    sensitivity = window.get("selection_sensitivity", {})
    runs = [
        run.get("non_overlapping", {})
        for run in sensitivity.get("runs", [])
        if isinstance(run, dict) and isinstance(run.get("non_overlapping"), dict)
    ]
    uncertainty = _ci_diagnostics(runs, baseline)
    return {
        "baseline": {
            "samples": baseline.get("samples"),
            "hit_rate_pct": baseline.get("hit_rate_pct"),
            "mean_signed_return_pct": baseline.get("mean_signed_return_pct"),
            "mean_directionally_signed_excess_pct": baseline.get(
                "mean_directionally_signed_excess_pct"
            ),
            "mean_signed_return_bootstrap_95pct_ci": baseline.get(
                "mean_signed_return_bootstrap_95pct_ci"
            ),
        },
        "seed_run_distributions": _metric_distributions(runs),
        "uncertainty": uncertainty,
        "qualification": _qualify(
            baseline, sensitivity, minimum_samples=minimum_samples,
            uncertainty=uncertainty,
        ),
        "seed_run_count": len(runs),
    }


def analyze_signal_stability(
    report: Mapping[str, Any],
    *,
    minimum_full_period_samples: int = 20,
    minimum_reserved_test_samples: int = 10,
) -> dict[str, Any]:
    """Summarize V16.16 results and qualify evidence without optimizing seeds."""
    if report.get("version") != "V16.16":
        raise ValueError("Input must be a V16.16 selection-sensitivity report.")
    if report.get("research_only") is not True:
        raise ValueError("Input report must explicitly be research_only.")
    if report.get("orders_placed") is not False:
        raise ValueError("Input report must explicitly confirm orders_placed=false.")
    if minimum_full_period_samples < 1 or minimum_reserved_test_samples < 1:
        raise ValueError("Minimum sample requirements must be positive integers.")

    results: dict[str, Any] = {}
    for ticker, ticker_data in report.get("results", {}).items():
        if not isinstance(ticker_data, dict):
            continue
        horizons: dict[str, Any] = {}
        for horizon, horizon_data in ticker_data.get("horizons", {}).items():
            if not isinstance(horizon_data, dict):
                continue
            full = horizon_data.get("all_periods", {})
            test = horizon_data.get("reserved_test", {})
            horizons[str(horizon)] = {
                "all_periods": _analyze_window(
                    full, minimum_samples=minimum_full_period_samples
                ),
                "reserved_test": _analyze_window(
                    test, minimum_samples=minimum_reserved_test_samples
                ),
            }
        results[str(ticker)] = {"horizons": horizons}

    if not results:
        raise ValueError("Input report contains no ticker/horizon results.")

    return {
        "version": "V16.17",
        "method": "seed_run_distribution_and_minimum_evidence_qualification",
        "research_only": True,
        "model_fitted": False,
        "thresholds_fitted": False,
        "signal_rules_changed": False,
        "ai_final_filter_used": False,
        "options_pnl_calculated": False,
        "orders_placed": False,
        "source_version": "V16.16",
        "minimum_full_period_samples": minimum_full_period_samples,
        "minimum_reserved_test_samples": minimum_reserved_test_samples,
        "qualification_policy": {
            "positive_or_negative_status_requires": [
                "baseline and median seed-run sample counts meet the applicable minimum",
                "neither directional mean nor benchmark-relative excess changes sign across seed starts",
                "neither primary seed-run mean range crosses zero",
                "baseline directional return and benchmark-relative excess have the same non-zero sign",
            ],
            "reserved_test_is_separate": True,
            "seed_runs_are_independent": False,
            "best_seed_selection_allowed": False,
        },
        "interpretation_warnings": [
            "Seed-run percentiles describe sensitivity to the starting signal; seed runs overlap and are not independent samples.",
            "Minimum sample qualification is an evidence screen, not proof of predictive edge or profitability.",
            "A reserved-test result below its minimum remains INSUFFICIENT_EVIDENCE regardless of its observed return.",
            "A positive point estimate is not promotion-qualified when the baseline or most seed-run bootstrap intervals include zero.",
            "Bootstrap intervals are descriptive and do not remove market-regime dependence.",
            "Underlying-stock returns are not options P&L; option liquidity, Greeks, spreads, fills, slippage, fees, and portfolio risk are not modeled.",
            "This report does not use AI as a final signal filter and does not alter any scanner decision.",
        ],
        "results": results,
    }
