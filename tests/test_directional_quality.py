import pytest

from scangrok.research.directional_quality import analyze_directional_signal_quality


def observations(count=200):
    rows = []
    for index in range(count):
        side = "BULLISH" if index % 2 == 0 else "BEARISH"
        signed_return = 1.0 if index % 3 else -0.5
        rows.append({
            "session": f"2024-{(index // 28) + 1:02d}-{(index % 28) + 1:02d}",
            "directional_signal": True,
            "directional_signal_direction": side,
            "vix_regime": "HIGH" if index % 4 == 0 else "NORMAL",
            "stock_trend_regime": ("UPTREND", "DOWNTREND", "MIXED")[index % 3],
            "outcomes": {
                "5": {
                    "directionally_signed_return_pct": signed_return,
                    "directional_hit": signed_return > 0,
                    "stock_return_pct": signed_return if side == "BULLISH" else -signed_return,
                    "spy_return_pct": 0.25,
                    "stock_minus_spy_return_pct": (
                        (signed_return if side == "BULLISH" else -signed_return) - 0.25
                    ),
                    "directionally_signed_excess_return_pct": (
                        (signed_return if side == "BULLISH" else -signed_return) - 0.25
                    ) * (1 if side == "BULLISH" else -1),
                    "momentum_baseline_signed_return_pct": signed_return,
                },
                "10": {
                    "directionally_signed_return_pct": signed_return * 1.5,
                    "directional_hit": signed_return > 0,
                    "stock_return_pct": (
                        signed_return * 1.5 if side == "BULLISH" else -signed_return * 1.5
                    ),
                    "spy_return_pct": 0.5,
                    "stock_minus_spy_return_pct": (
                        (signed_return * 1.5 if side == "BULLISH" else -signed_return * 1.5) - 0.5
                    ),
                    "directionally_signed_excess_return_pct": (
                        (signed_return * 1.5 if side == "BULLISH" else -signed_return * 1.5) - 0.5
                    ) * (1 if side == "BULLISH" else -1),
                    "momentum_baseline_signed_return_pct": signed_return * 1.5,
                },
            },
        })
    return rows


def test_quality_report_has_purged_chronological_partitions_and_metrics():
    result = analyze_directional_signal_quality(
        observations(), horizons=(5, 10), minimum_interpretive_samples=5
    )

    assert result["research_only"] is True
    assert result["model_fitted"] is False
    assert result["orders_placed"] is False
    assert result["purged_decision_sessions_per_boundary"] == 10
    assert result["partition_decision_sessions"]["train"] == 110
    assert result["partition_decision_sessions"]["validation"] == 30
    assert result["partition_decision_sessions"]["test"] == 40
    assert (
        result["partition_bounds"]["train"]["end"]
        < result["partition_bounds"]["validation"]["start"]
    )
    assert (
        result["partition_bounds"]["validation"]["end"]
        < result["partition_bounds"]["test"]["start"]
    )

    horizon = result["horizons"]["5"]
    assert horizon["all_periods"]["samples"] == 200
    assert horizon["all_periods"]["hit_rate_pct"] == pytest.approx(66.5)
    assert horizon["all_periods"]["hit_rate_wilson_95pct_ci"] is not None
    assert horizon["all_periods"]["matched_buy_and_hold"]["samples"] == 200
    assert horizon["all_periods"]["matched_momentum"]["samples"] == 200
    assert horizon["all_periods_by_side"]["BULLISH"]["samples"] == 100
    assert horizon["all_periods_by_side"]["BEARISH"]["samples"] == 100
    assert horizon["all_periods_by_vix_regime"]["HIGH"]["samples"] == 50
    assert horizon["chronological_partitions"]["test"]["samples"] == 40


def test_quality_report_warns_when_partition_samples_are_small():
    result = analyze_directional_signal_quality(
        observations(100), horizons=(5,), minimum_interpretive_samples=30
    )
    assert any("below the 30-sample" in warning for warning in result["warnings"])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"train_fraction": 1.0},
        {"validation_fraction": 1.0},
        {"train_fraction": 0.8, "validation_fraction": 0.3},
        {"minimum_interpretive_samples": 0},
    ],
)
def test_quality_report_rejects_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        analyze_directional_signal_quality(observations(), horizons=(5,), **kwargs)


def test_quality_report_rejects_duplicate_or_missing_sessions():
    rows = observations()
    rows[1]["session"] = rows[0]["session"]
    with pytest.raises(ValueError, match="unique"):
        analyze_directional_signal_quality(rows, horizons=(5,))

    rows = observations()
    rows[0]["session"] = ""
    with pytest.raises(ValueError, match="unique"):
        analyze_directional_signal_quality(rows, horizons=(5,))



def test_v1614_benchmark_comparison_uses_all_sessions_and_matched_signal_dates():
    rows = observations(200)
    for index, row in enumerate(rows):
        if index % 2:
            row["directional_signal"] = False
            row["directional_signal_direction"] = None
        else:
            # Keep 100 signal rows, split evenly across bullish and bearish.
            row["directional_signal_direction"] = (
                "BULLISH" if (index // 2) % 2 == 0 else "BEARISH"
            )

    result = analyze_directional_signal_quality(
        rows, horizons=(5, 10), minimum_interpretive_samples=5
    )
    comparison = result["horizons"]["5"]["benchmark_comparison"]

    assert comparison["all_decision_sessions"]["stock"]["samples"] == 200
    assert comparison["all_decision_sessions"]["spy"]["samples"] == 200
    assert comparison["matched_signal_dates"]["stock"]["samples"] == 100
    assert comparison["matched_signal_dates"]["spy"]["samples"] == 100
    assert comparison["matched_signal_dates"]["directional_excess"]["samples"] == 100
    assert comparison["all_decision_sessions_by_stock_trend"]["UPTREND"]["stock"]["samples"] > 0
    assert comparison["all_decision_sessions_by_stock_trend"]["DOWNTREND"]["stock"]["samples"] > 0
    assert comparison["matched_signal_dates_by_side"]["BULLISH"]["stock"]["samples"] == 50
    assert comparison["matched_signal_dates_by_side"]["BEARISH"]["stock"]["samples"] == 50
    test_partition = result["horizons"]["5"]["chronological_partitions"]["test"]
    assert (
        test_partition["benchmark_comparison"]
        ["all_decision_sessions_by_stock_trend"]["UPTREND"]["stock"]["samples"] > 0
    )
    assert set(comparison["matched_signal_dates_by_stock_trend"]) == {
        "UPTREND", "DOWNTREND", "MIXED"
    }


def test_v1614_benchmark_metrics_expose_missing_spy_data_as_missing():
    rows = observations(200)
    for row in rows:
        for outcome in row["outcomes"].values():
            outcome.pop("spy_return_pct")
            outcome.pop("stock_minus_spy_return_pct")
            outcome.pop("directionally_signed_excess_return_pct")

    result = analyze_directional_signal_quality(rows, horizons=(5,))
    comparison = result["horizons"]["5"]["benchmark_comparison"]
    assert comparison["matched_signal_dates"]["spy"]["samples"] == 0
    assert comparison["matched_signal_dates"]["directional_excess"]["mean_pct"] is None
