from datetime import date, timedelta

import pytest

from scangrok.research.non_overlapping_diagnostics import (
    analyze_non_overlapping_signal_quality,
)


def make_observations(count=100):
    rows = []
    start = date(2024, 1, 1)
    for index in range(count):
        signed = 1.0 if index % 3 else -0.5
        rows.append({
            "session": (start + timedelta(days=index)).isoformat(),
            "directional_signal": index % 2 == 0,
            "directional_signal_direction": "BULLISH" if index % 2 == 0 else None,
            "outcomes": {
                "5": {
                    "directionally_signed_return_pct": signed,
                    "directionally_signed_excess_return_pct": signed - 0.1,
                },
                "10": {
                    "directionally_signed_return_pct": signed * 1.2,
                    "directionally_signed_excess_return_pct": signed * 1.2 - 0.1,
                },
            },
        })
    return rows


def test_v1616_reports_every_eligible_signal_seed_and_metric_ranges():
    rows = make_observations()
    result = analyze_non_overlapping_signal_quality(
        rows, horizons=(5, 10), bootstrap_samples=200, random_seed=1616
    )

    assert result["version"] == "V16.16"
    assert result["method"] == "each_eligible_signal_seed_chronological_greedy_non_overlapping_sensitivity"
    assert result["research_only"] is True
    assert result["model_fitted"] is False
    assert result["thresholds_fitted"] is False
    assert result["signal_rules_changed"] is False
    assert result["options_pnl_calculated"] is False
    assert result["orders_placed"] is False

    five = result["horizons"]["5"]["all_periods"]["selection_sensitivity"]
    assert five["offset_count"] == 50
    assert five["starting_signal_count"] == 50
    assert [run["start_signal_session"] for run in five["runs"]][0] == rows[0]["session"]
    assert len({tuple(run["non_overlapping"]["selected_sessions"]) for run in five["runs"]}) > 1
    assert five["conclusion_sign_changes"]["mean_signed_return_pct"]["conclusion_changes_sign"] is True
    assert five["conclusion_sign_changes"]["mean_directionally_signed_excess_pct"]["conclusion_changes_sign"] is True
    assert five["ranges_across_offsets"]["samples"]["min"] <= five["ranges_across_offsets"]["samples"]["max"]
    assert five["ranges_across_offsets"]["hit_rate_pct"]["min"] is not None

    for run in five["runs"]:
        selected = run["non_overlapping"]["selected_sessions"]
        positions = [
            next(i for i, row in enumerate(rows) if row["session"] == session)
            for session in selected
        ]
        assert all(right - left >= 5 for left, right in zip(positions, positions[1:]))


def test_v1616_seed_runs_are_deterministic():
    rows = make_observations()
    first = analyze_non_overlapping_signal_quality(
        rows, horizons=(5,), bootstrap_samples=250, random_seed=7
    )
    second = analyze_non_overlapping_signal_quality(
        rows, horizons=(5,), bootstrap_samples=250, random_seed=7
    )
    assert (
        first["horizons"]["5"]["all_periods"]["selection_sensitivity"]
        == second["horizons"]["5"]["all_periods"]["selection_sensitivity"]
    )


def test_v1616_reserved_test_seeds_are_isolated_to_test_window():
    rows = make_observations()
    result = analyze_non_overlapping_signal_quality(
        rows, horizons=(5,), bootstrap_samples=100
    )
    test = result["horizons"]["5"]["reserved_test"]
    assert test["decision_sessions"] == 20
    assert test["selection_sensitivity"]["offset_count"] == 10
    assert test["selection_sensitivity"]["starting_signal_count"] == 10
    test_start = result["reserved_test_start"]
    assert all(
        session >= test_start
        for run in test["selection_sensitivity"]["runs"]
        for session in run["non_overlapping"]["selected_sessions"]
    )


def test_v1616_empty_signals_are_explicit_not_zero_edge():
    rows = make_observations()
    for row in rows:
        row["directional_signal"] = False
    result = analyze_non_overlapping_signal_quality(rows, horizons=(5,))
    full = result["horizons"]["5"]["all_periods"]["selection_sensitivity"]
    assert full["offset_count"] == 0
    assert full["starting_signal_count"] == 0
    assert full["ranges_across_offsets"]["hit_rate_pct"] == {"min": None, "max": None}
    assert full["runs"] == []
    assert full["conclusion_sign_changes"]["mean_signed_return_pct"]["conclusion_changes_sign"] is False


@pytest.mark.parametrize(
    "kwargs",
    [
        {"horizons": ()},
        {"horizons": (0,)},
        {"horizons": (True,)},
        {"horizons": (5,), "bootstrap_samples": -1},
    ],
)
def test_v1616_rejects_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        analyze_non_overlapping_signal_quality(make_observations(), **kwargs)


def test_v1616_rejects_duplicate_or_missing_sessions():
    rows = make_observations()
    rows[1]["session"] = rows[0]["session"]
    with pytest.raises(ValueError, match="unique"):
        analyze_non_overlapping_signal_quality(rows, horizons=(5,))

    rows = make_observations()
    rows[0]["session"] = ""
    with pytest.raises(ValueError, match="unique"):
        analyze_non_overlapping_signal_quality(rows, horizons=(5,))
