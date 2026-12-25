import numpy as np
import pandas as pd
import pytest

from scangrok.research.regime_validation import validate_regime_walk_forward


def market_frame(periods=150, trend=0.0008):
    dates = pd.bdate_range("2024-01-02", periods=periods)
    close = 100.0 * np.exp(np.arange(periods) * trend)
    return pd.DataFrame(
        {"high": close * 1.005, "low": close * 0.995, "close": close},
        index=dates,
    )


def test_walk_forward_uses_future_bars_only_for_outcomes():
    spy = market_frame(trend=0.003)
    stock = market_frame(trend=0.003)
    vix = market_frame(trend=0.0)
    vix["close"] = 18.0
    vix["high"] = 18.1
    vix["low"] = 17.9

    result = validate_regime_walk_forward(
        spy, stock, vix_daily=vix, horizons=(5, 10), min_history_sessions=55
    )

    assert result["thresholds_fitted"] is False
    assert result["decision_samples"] > 0
    assert result["first_decision_date"] == spy.index[54].date().isoformat()
    assert set(result["horizons"]) == {"5", "10"}
    assert result["horizons"]["5"]["directional_samples"] > 0
    assert result["horizons"]["5"]["directional_hit_rate_pct"] == 100.0
    assert result["horizons"]["10"]["mean_directionally_signed_return_pct"] > 0
    first = result["observations"][0]
    assert first["stock_trend_regime"] == "UPTREND"
    assert first["outcomes"]["5"]["spy_return_pct"] > 0
    assert first["outcomes"]["5"]["stock_minus_spy_return_pct"] == pytest.approx(0.0)
    assert "directionally_signed_excess_return_pct" in first["outcomes"]["5"]


def test_walk_forward_rejects_insufficient_history():
    with pytest.raises(ValueError, match="Insufficient aligned history"):
        validate_regime_walk_forward(
            market_frame(70), market_frame(70), horizons=(20,), min_history_sessions=55
        )


def test_walk_forward_rejects_non_datetime_index():
    frame = market_frame()
    frame.index = range(len(frame))
    with pytest.raises((TypeError, ValueError)):
        validate_regime_walk_forward(frame, market_frame(), horizons=(5,))



def test_walk_forward_reports_momentum_baseline_and_regime_splits():
    spy = market_frame(trend=0.003)
    stock = market_frame(trend=0.003)
    vix = market_frame(trend=0.0)
    vix["close"] = 18.0
    vix["high"] = 18.1
    vix["low"] = 17.9

    result = validate_regime_walk_forward(
        spy, stock, vix_daily=vix, horizons=(5,), min_history_sessions=55
    )

    summary = result["horizons"]["5"]
    assert summary["momentum_baseline_samples"] == result["decision_samples"]
    assert summary["momentum_baseline_hit_rate_pct"] == 100.0
    assert summary["directional_by_stock_regime"]["BULLISH"]["samples"] > 0
    assert result["signal_diagnostics"]["directional_signal_counts_by_side"]["BULLISH"] > 0


def test_walk_forward_tracks_bearish_direction_separately():
    spy = market_frame(trend=-0.003)
    stock = market_frame(trend=-0.003)
    vix = market_frame(trend=0.0)
    vix["close"] = 18.0
    vix["high"] = 18.1
    vix["low"] = 17.9

    result = validate_regime_walk_forward(
        spy, stock, vix_daily=vix, horizons=(5,), min_history_sessions=55
    )

    assert result["signal_diagnostics"]["directional_signal_counts_by_side"]["BEARISH"] > 0
    assert result["horizons"]["5"]["directional_by_stock_regime"]["BEARISH"]["samples"] > 0
    assert result["horizons"]["5"]["directional_by_stock_regime"]["BEARISH"]["hit_rate_pct"] == 100.0

    summary = result["horizons"]["5"]
    # Momentum direction shares the policy's 20-session return-sign condition;
    # buy-and-hold is an independent same-date reference for bearish signals.
    assert summary["matched_momentum_direction_agreement_pct"] == 100.0
    assert (
        summary["directional_hit_rate_pct"]
        == summary["matched_momentum_baseline_hit_rate_pct"]
    )
    assert summary["matched_buy_and_hold_samples"] == summary["directional_samples"]
    assert summary["matched_buy_and_hold_hit_rate_pct"] == 0.0
    assert summary["matched_buy_and_hold_mean_return_pct"] < 0
