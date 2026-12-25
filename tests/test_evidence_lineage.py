from copy import deepcopy

import pytest

from scangrok.research.evidence_lineage import reconcile_evidence_lineage


def _summary(sessions):
    return {"samples": len(sessions), "selected_sessions": list(sessions)}


def _window(sessions):
    return {
        "non_overlapping": _summary(sessions),
        "selection_sensitivity": {
            "runs": [
                {
                    "start_signal_session": sessions[0],
                    "non_overlapping": _summary(sessions),
                }
            ]
        },
    }


def _inputs():
    observations = []
    for i in range(20):
        observations.append({
            "session": f"2025-01-{i + 1:02d}",
            "directional_signal": True,
            "outcomes": {"5": {"directionally_signed_return_pct": 1.0}},
        })
    full = [row["session"] for row in observations[:16:5]]
    test = [row["session"] for row in observations[16::]]
    # Use valid spacing within the holdout as well.
    test = [observations[16]["session"]]
    selection_horizon = {
        "all_periods": _window(full),
        "reserved_test": _window(test),
    }
    stability_horizon = {
        "all_periods": {"qualification": {"baseline_samples": len(full)}},
        "reserved_test": {"qualification": {"baseline_samples": len(test)}},
    }
    depth_horizon = {}
    for key, value in selection_horizon.items():
        selected = value["non_overlapping"]["selected_sessions"]
        depth_horizon[key] = {
            "baseline_selected_sessions": len(selected),
            "baseline_sessions_matched_to_source": len(selected),
            "baseline_session_match_pct": 100.0,
        }
    walk = {
        "version": "V16.14", "research_only": True, "orders_placed": False,
        "results": {"AAPL": {"history_period": "10y", "observations": observations}},
    }
    selection = {
        "version": "V16.16", "research_only": True, "orders_placed": False,
        "results": {"AAPL": {"horizons": {"5": selection_horizon}}},
    }
    stability = {
        "version": "V16.17", "research_only": True, "orders_placed": False,
        "results": {"AAPL": {"horizons": {"5": stability_horizon}}},
    }
    depth = {
        "version": "V16.18", "research_only": True, "orders_placed": False,
        "source_versions": {
            "walk_forward": "V16.14",
            "selection_sensitivity": "V16.16",
            "signal_stability": "V16.17",
        },
        "results": {"AAPL": {"horizons": {"5": depth_horizon}}},
    }
    return walk, selection, stability, depth


def test_v1619_passes_matching_lineage_counts_and_holdout_sessions():
    result = reconcile_evidence_lineage(*_inputs())
    assert result["summary"]["status"] == "PASS"
    assert result["source_sha256"]["selection_sensitivity"]
    assert result["results"]["AAPL"]["horizons"]["5"]["reserved_test"]["status"] == "PASS"
    assert result["ai_final_filter_used"] is False
    assert result["orders_placed"] is False


def test_v1619_detects_v1617_population_mismatch():
    inputs = list(_inputs())
    inputs[2] = deepcopy(inputs[2])
    inputs[2]["results"]["AAPL"]["horizons"]["5"]["all_periods"]["qualification"]["baseline_samples"] = 99
    result = reconcile_evidence_lineage(*inputs)
    assert result["summary"]["status"] == "RECONCILIATION_REQUIRED"
    assert result["summary"]["v16_17_population_mismatches"] == 1


def test_v1619_detects_unmapped_or_duplicate_selected_sessions():
    inputs = list(_inputs())
    baseline = inputs[1]["results"]["AAPL"]["horizons"]["5"]["all_periods"]["non_overlapping"]
    baseline["selected_sessions"] = ["2024-12-31", "2025-01-01", "2025-01-01"]
    baseline["samples"] = 3
    result = reconcile_evidence_lineage(*inputs)
    audit = result["results"]["AAPL"]["horizons"]["5"]["all_periods"]["baseline"]
    assert audit["passed"] is False
    assert audit["unique_sessions"] is False
    assert audit["missing_sessions"] == ["2024-12-31"]


def test_v1619_detects_seed_horizon_spacing_violation():
    inputs = list(_inputs())
    run = inputs[1]["results"]["AAPL"]["horizons"]["5"]["all_periods"]["selection_sensitivity"]["runs"][0]
    run["non_overlapping"]["selected_sessions"] = ["2025-01-01", "2025-01-03"]
    run["non_overlapping"]["samples"] = 2
    result = reconcile_evidence_lineage(*inputs)
    audit = result["results"]["AAPL"]["horizons"]["5"]["all_periods"]["seed_runs"][0]
    assert audit["minimum_horizon_spacing"] is False
    assert audit["passed"] is False


def test_v1619_all_periods_may_include_reserved_test_but_test_window_may_not_leak():
    inputs = list(_inputs())
    # Full-period results legitimately use the entire history.
    result = reconcile_evidence_lineage(*inputs)
    full = result["results"]["AAPL"]["horizons"]["5"]["all_periods"]["baseline"]
    assert full["within_expected_window"] is True

    # The reserved-test subset must remain within the final chronological 20%.
    inputs[1]["results"]["AAPL"]["horizons"]["5"]["reserved_test"]["non_overlapping"]["selected_sessions"] = [
        "2025-01-01"
    ]
    inputs[1]["results"]["AAPL"]["horizons"]["5"]["reserved_test"]["non_overlapping"]["samples"] = 1
    result = reconcile_evidence_lineage(*inputs)
    audit = result["results"]["AAPL"]["horizons"]["5"]["reserved_test"]["baseline"]
    assert audit["within_expected_window"] is False
    assert audit["passed"] is False


@pytest.mark.parametrize(
    "index,updates",
    [
        (0, {"version": "V16.13"}),
        (1, {"orders_placed": True}),
        (2, {"research_only": False}),
        (3, {"source_versions": {"walk_forward": "V16.12"}}),
    ],
)
def test_v1619_rejects_invalid_source_metadata(index, updates):
    inputs = list(_inputs())
    inputs[index].update(updates)
    with pytest.raises(ValueError):
        reconcile_evidence_lineage(*inputs)



def test_v1619_fails_when_source_reports_have_different_ticker_coverage():
    inputs = list(_inputs())
    inputs[3]["results"] = {}
    result = reconcile_evidence_lineage(*inputs)
    assert result["ticker_coverage_matches"] is False
    assert result["summary"]["status"] == "RECONCILIATION_REQUIRED"


def test_v1619_fails_when_source_reports_have_different_horizon_coverage():
    inputs = list(_inputs())
    inputs[2]["results"]["AAPL"]["horizons"].pop("5")
    result = reconcile_evidence_lineage(*inputs)
    assert result["summary"]["status"] == "RECONCILIATION_REQUIRED"
    assert result["results"]["AAPL"]["horizon_coverage_matches"] is False
