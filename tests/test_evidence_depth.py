from copy import deepcopy

import pytest

from scangrok.research.evidence_depth import analyze_evidence_depth


def _summary(sessions):
    return {
        "samples": len(sessions),
        "selected_sessions": list(sessions),
    }


def _window(sessions, *, seed_sessions=None):
    seed_sessions = list(seed_sessions if seed_sessions is not None else sessions)
    return {
        "non_overlapping": _summary(sessions),
        "selection_sensitivity": {
            "runs": [
                {
                    "start_signal_session": seed_sessions[0] if seed_sessions else None,
                    "non_overlapping": _summary(seed_sessions),
                },
                {
                    "start_signal_session": seed_sessions[0] if seed_sessions else None,
                    "non_overlapping": _summary(seed_sessions),
                },
            ]
        },
    }


def make_inputs():
    observations = []
    for i in range(12):
        date = f"2025-01-{i + 1:02d}"
        side = "BULLISH" if i % 2 == 0 else "BEARISH"
        ret = 1.0 if i % 2 == 0 else -0.5
        excess = 0.4 if i % 2 == 0 else -0.2
        observations.append({
            "session": date,
            "policy_status": "APPROVED_DIRECTIONAL",
            "spy_regime": "BULLISH" if i < 8 else "BEARISH",
            "stock_regime": side,
            "stock_trend_regime": "UPTREND" if i < 8 else "DOWNTREND",
            "vix_regime": "LOW" if i < 6 else "HIGH",
            "vix_status": "AVAILABLE",
            "directional_signal": True,
            "directional_signal_direction": side,
            "outcomes": {
                "5": {
                    "directionally_signed_return_pct": ret,
                    "directionally_signed_excess_return_pct": excess,
                }
            },
        })
    selected = [row["session"] for row in observations]
    source_window = _window(selected)
    test_window = _window(selected[-6:])
    walk = {
        "version": "V16.14",
        "research_only": True,
        "orders_placed": False,
        "results": {
            "AAPL": {
                "history_period": "5y",
                "observations": observations,
            }
        },
    }
    selection = {
        "version": "V16.16",
        "research_only": True,
        "orders_placed": False,
        "results": {
            "AAPL": {
                "horizons": {
                    "5": {
                        "all_periods": deepcopy(source_window),
                        "reserved_test": deepcopy(test_window),
                    }
                }
            }
        },
    }
    stability = {
        "version": "V16.17",
        "research_only": True,
        "orders_placed": False,
        "results": {
            "AAPL": {
                "horizons": {
                    "5": {
                        "all_periods": {"qualification": {"status": "INSUFFICIENT_EVIDENCE"}},
                        "reserved_test": {"qualification": {"status": "INSUFFICIENT_EVIDENCE"}},
                    }
                }
            }
        },
    }
    return walk, selection, stability


def test_v1618_joins_selected_sessions_and_breaks_down_regimes():
    walk, selection, stability = make_inputs()
    result = analyze_evidence_depth(walk, selection, stability)
    full = result["results"]["AAPL"]["horizons"]["5"]["all_periods"]
    assert result["version"] == "V16.18"
    assert full["baseline_sessions_matched_to_source"] == 12
    assert full["baseline_session_match_pct"] == 100.0
    assert full["regime_analysis"]["stock_trend_regime"]["regime_count"] == 2
    assert full["v16_17_qualification"]["status"] == "INSUFFICIENT_EVIDENCE"
    assert result["ai_final_filter_used"] is False
    assert result["orders_placed"] is False


def test_v1618_keeps_reserved_test_separate_and_applies_lower_depth_floor():
    walk, selection, stability = make_inputs()
    result = analyze_evidence_depth(
        walk, selection, stability,
        minimum_regime_samples_full_period=10,
        minimum_regime_samples_reserved_test=5,
    )
    test = result["results"]["AAPL"]["horizons"]["5"]["reserved_test"]
    assert test["baseline_selected_sessions"] == 6
    assert test["regime_analysis"]["stock_trend_regime"]["regimes"]["DOWNTREND"][
        "status"
    ] == "INSUFFICIENT_REGIME_DEPTH"


def test_v1618_warns_when_selected_sessions_are_missing_from_source():
    walk, selection, stability = make_inputs()
    selection["results"]["AAPL"]["horizons"]["5"]["all_periods"]["non_overlapping"][
        "selected_sessions"
    ].append("2024-12-31")
    result = analyze_evidence_depth(walk, selection, stability)
    full = result["results"]["AAPL"]["horizons"]["5"]["all_periods"]
    assert full["baseline_session_match_pct"] < 100
    assert full["source_coverage_warning"] is not None


@pytest.mark.parametrize(
    "updates",
    [
        ({"version": "V16.13"}, None, None),
        (None, {"orders_placed": True}, None),
        (None, None, {"research_only": False}),
    ],
)
def test_v1618_rejects_unsupported_or_unsafe_source_reports(updates):
    walk, selection, stability = make_inputs()
    walk_update, selection_update, stability_update = updates
    if walk_update:
        walk.update(walk_update)
    if selection_update:
        selection.update(selection_update)
    if stability_update:
        stability.update(stability_update)
    with pytest.raises(ValueError):
        analyze_evidence_depth(walk, selection, stability)


def test_v1618_rejects_non_positive_regime_sample_floors():
    walk, selection, stability = make_inputs()
    with pytest.raises(ValueError):
        analyze_evidence_depth(
            walk, selection, stability,
            minimum_regime_samples_full_period=0,
        )



def test_v1618_keeps_regimes_seen_only_in_later_seed_runs():
    walk, selection, stability = make_inputs()
    window = selection["results"]["AAPL"]["horizons"]["5"]["all_periods"]
    window["non_overlapping"]["selected_sessions"] = [
        row["session"] for row in walk["results"]["AAPL"]["observations"][:6]
    ]
    window["selection_sensitivity"]["runs"][1]["non_overlapping"][
        "selected_sessions"
    ] = [
        row["session"] for row in walk["results"]["AAPL"]["observations"]
    ]
    result = analyze_evidence_depth(walk, selection, stability)
    regimes = result["results"]["AAPL"]["horizons"]["5"]["all_periods"][
        "regime_analysis"
    ]["stock_trend_regime"]["regimes"]
    assert "DOWNTREND" in regimes
    assert regimes["DOWNTREND"]["baseline"]["samples"] == 0
    assert regimes["DOWNTREND"]["status"] == "INSUFFICIENT_REGIME_DEPTH"
