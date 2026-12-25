from copy import deepcopy

import pytest

from scangrok.research.signal_stability import analyze_signal_stability


def make_report(samples=24, test_samples=12):
    def summary(count, mean=1.0, excess=0.5, ci=None):
        return {
            "samples": count,
            "hit_rate_pct": 60.0,
            "mean_signed_return_pct": mean,
            "mean_directionally_signed_excess_pct": excess,
            "mean_signed_return_bootstrap_95pct_ci": ci or [0.1, 1.5],
        }

    def sensitivity(count, mean=1.0, excess=0.5, changes=False):
        run = {
            "samples": count,
            "hit_rate_pct": 60.0,
            "mean_signed_return_pct": mean,
            "mean_directionally_signed_excess_pct": excess,
            "mean_signed_return_bootstrap_95pct_ci": [0.1, 1.5],
        }
        return {
            "runs": [
                {"non_overlapping": deepcopy(run)},
                {"non_overlapping": deepcopy(run)},
            ],
            "ranges_across_offsets": {
                "samples": {"min": count, "max": count},
                "hit_rate_pct": {"min": 55.0, "max": 65.0},
                "mean_signed_return_pct": {
                    "min": -0.2 if changes else mean - 0.1,
                    "max": mean + 0.1,
                },
                "mean_directionally_signed_excess_pct": {
                    "min": -0.1 if changes else excess - 0.1,
                    "max": excess + 0.1,
                },
            },
            "conclusion_sign_changes": {
                "mean_signed_return_pct": {"conclusion_changes_sign": changes},
                "mean_directionally_signed_excess_pct": {"conclusion_changes_sign": changes},
            },
        }

    return {
        "version": "V16.16",
        "research_only": True,
        "orders_placed": False,
        "results": {
            "AAPL": {
                "horizons": {
                    "5": {
                        "all_periods": {
                            "non_overlapping": summary(samples),
                            "selection_sensitivity": sensitivity(samples),
                        },
                        "reserved_test": {
                            "non_overlapping": summary(test_samples),
                            "selection_sensitivity": sensitivity(test_samples),
                        },
                    }
                }
            }
        },
    }


def test_v1617_reports_seed_distribution_and_qualifies_sufficient_consistent_evidence():
    result = analyze_signal_stability(make_report())
    full = result["results"]["AAPL"]["horizons"]["5"]["all_periods"]
    assert result["version"] == "V16.17"
    assert full["seed_run_distributions"]["mean_signed_return_pct"]["median"] == 1.0
    assert full["qualification"]["status"] == "CONSISTENT_POSITIVE"
    assert full["qualification"]["qualified_for_promotion"] is True
    assert result["research_only"] is True
    assert result["ai_final_filter_used"] is False
    assert result["orders_placed"] is False


def test_v1617_rejects_tiny_reserved_test_even_when_return_is_positive():
    report = make_report(test_samples=3)
    result = analyze_signal_stability(report)
    test = result["results"]["AAPL"]["horizons"]["5"]["reserved_test"]
    assert test["qualification"]["status"] == "INSUFFICIENT_EVIDENCE"
    assert test["qualification"]["qualified_for_promotion"] is False


def test_v1617_flags_selection_sign_instability():
    report = make_report()
    sensitivity = report["results"]["AAPL"]["horizons"]["5"]["all_periods"]["selection_sensitivity"]
    sensitivity["ranges_across_offsets"]["mean_signed_return_pct"] = {
        "min": -1.0, "max": 2.0
    }
    sensitivity["conclusion_sign_changes"]["mean_signed_return_pct"][
        "conclusion_changes_sign"
    ] = True
    result = analyze_signal_stability(report)
    full = result["results"]["AAPL"]["horizons"]["5"]["all_periods"]
    assert full["qualification"]["status"] == "SELECTION_SENSITIVE"
    assert full["qualification"]["qualified_for_promotion"] is False


@pytest.mark.parametrize(
    "updates",
    [
        {"version": "V16.15"},
        {"research_only": False},
        {"orders_placed": True},
    ],
)
def test_v1617_rejects_unsupported_or_unsafe_input_metadata(updates):
    report = make_report()
    report.update(updates)
    with pytest.raises(ValueError):
        analyze_signal_stability(report)


def test_v1617_rejects_non_positive_minimum_samples():
    with pytest.raises(ValueError):
        analyze_signal_stability(make_report(), minimum_full_period_samples=0)



def test_v1617_does_not_promote_consistent_negative_evidence():
    report = make_report()
    window = report["results"]["AAPL"]["horizons"]["5"]["all_periods"]
    window["non_overlapping"]["mean_signed_return_pct"] = -1.0
    window["non_overlapping"]["mean_directionally_signed_excess_pct"] = -0.5
    sensitivity = window["selection_sensitivity"]
    for run in sensitivity["runs"]:
        run["non_overlapping"]["mean_signed_return_pct"] = -1.0
        run["non_overlapping"]["mean_directionally_signed_excess_pct"] = -0.5
    sensitivity["ranges_across_offsets"]["mean_signed_return_pct"] = {
        "min": -1.1, "max": -0.9
    }
    sensitivity["ranges_across_offsets"]["mean_directionally_signed_excess_pct"] = {
        "min": -0.6, "max": -0.4
    }
    result = analyze_signal_stability(report)
    qualification = result["results"]["AAPL"]["horizons"]["5"]["all_periods"]["qualification"]
    assert qualification["status"] == "CONSISTENT_NEGATIVE"
    assert qualification["evidence_qualified"] is True
    assert qualification["qualified_for_promotion"] is False


def test_v1617_flags_bootstrap_uncertainty_even_when_point_estimates_are_positive():
    report = make_report()
    window = report["results"]["AAPL"]["horizons"]["5"]["all_periods"]
    window["non_overlapping"]["mean_signed_return_bootstrap_95pct_ci"] = [-0.5, 2.0]
    result = analyze_signal_stability(report)
    qualification = result["results"]["AAPL"]["horizons"]["5"]["all_periods"]["qualification"]
    assert qualification["status"] == "WIDE_UNCERTAINTY"
    assert qualification["wide_uncertainty"] is True
    assert qualification["qualified_for_promotion"] is False
