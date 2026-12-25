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


def test_v1615_reports_overlapping_and_non_overlapping_samples():
    result = analyze_non_overlapping_signal_quality(
        make_observations(), horizons=(5, 10), bootstrap_samples=500
    )

    assert result["version"] == "V16.15"
    assert result["research_only"] is True
    assert result["model_fitted"] is False
    assert result["signal_rules_changed"] is False
    assert result["options_pnl_calculated"] is False
    assert result["orders_placed"] is False

    five = result["horizons"]["5"]["all_periods"]
    assert five["overlapping"]["samples"] == 50
    assert five["non_overlapping"]["samples"] < five["overlapping"]["samples"]
    assert five["signals_excluded_to_remove_overlap"] > 0
    selected = five["non_overlapping"]["selected_sessions"]
    positions = [
        next(i for i, row in enumerate(make_observations()) if row["session"] == session)
        for session in selected
    ]
    assert all(right - left >= 5 for left, right in zip(positions, positions[1:]))
    assert five["non_overlapping"]["mean_signed_return_bootstrap_95pct_ci"] is not None


def test_v1615_reports_reserved_test_separately():
    result = analyze_non_overlapping_signal_quality(
        make_observations(), horizons=(5,), bootstrap_samples=100
    )
    test = result["horizons"]["5"]["reserved_test"]
    assert test["decision_sessions"] == 20
    assert test["overlapping"]["samples"] == 10
    assert test["non_overlapping"]["samples"] <= test["overlapping"]["samples"]
    assert result["reserved_test_start"] == make_observations()[80]["session"]


def test_v1615_empty_signals_are_explicit_not_zero_edge():
    rows = make_observations()
    for row in rows:
        row["directional_signal"] = False
    result = analyze_non_overlapping_signal_quality(rows, horizons=(5,))
    summary = result["horizons"]["5"]["all_periods"]["non_overlapping"]
    assert summary["samples"] == 0
    assert summary["mean_signed_return_pct"] is None
    assert summary["hit_rate_pct"] is None


@pytest.mark.parametrize(
    "kwargs",
    [
        {"horizons": ()},
        {"horizons": (0,)},
        {"horizons": (True,)},
        {"horizons": (5,), "bootstrap_samples": -1},
    ],
)
def test_v1615_rejects_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        analyze_non_overlapping_signal_quality(make_observations(), **kwargs)


def test_v1615_rejects_duplicate_or_missing_sessions():
    rows = make_observations()
    rows[1]["session"] = rows[0]["session"]
    with pytest.raises(ValueError, match="unique"):
        analyze_non_overlapping_signal_quality(rows, horizons=(5,))

    rows = make_observations()
    rows[0]["session"] = ""
    with pytest.raises(ValueError, match="unique"):
        analyze_non_overlapping_signal_quality(rows, horizons=(5,))
