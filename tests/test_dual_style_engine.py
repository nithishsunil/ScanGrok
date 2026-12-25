
import numpy as np
import pandas as pd
import pytest

from scangrok.scanner.dual_style_engine import (
    DEFAULT_PROFILES,
    Direction,
    ScanProfile,
    SetupStatus,
    TradeStyle,
    scan_ticker,
)


def make_ohlc(closes):
    close = np.asarray(closes, dtype=float)

    return pd.DataFrame(
        {
            "high": close + 1.0,
            "low": close - 1.0,
            "close": close,
        }
    )


def make_datasets(short_term, swing):
    return {
        TradeStyle.SHORT_TERM: make_ohlc(short_term),
        TradeStyle.SWING: make_ohlc(swing),
    }


def test_returns_four_independent_results():
    prices = np.linspace(100, 120, 100)

    results = scan_ticker(
        "AAPL",
        make_datasets(prices, prices),
    )

    assert len(results) == 4

    assert {
        (result.style, result.direction)
        for result in results
    } == {
        (style, direction)
        for style in TradeStyle
        for direction in Direction
    }


def test_ticker_is_normalized_to_uppercase():
    prices = np.linspace(100, 120, 100)

    results = scan_ticker(
        "aapl",
        make_datasets(prices, prices),
    )

    assert all(result.ticker == "AAPL" for result in results)


def test_short_term_and_swing_use_separate_data():
    short_prices = np.linspace(100, 120, 100)
    swing_prices = np.linspace(120, 100, 100)

    results = scan_ticker(
        "TEST",
        make_datasets(short_prices, swing_prices),
    )

    short_results = [
        result for result in results
        if result.style == TradeStyle.SHORT_TERM
    ]

    swing_results = [
        result for result in results
        if result.style == TradeStyle.SWING
    ]

    assert all(result.bars == 100 for result in short_results)
    assert all(result.bars == 100 for result in swing_results)

    assert {
        result.timeframe for result in short_results
    } == {"5m"}

    assert {
        result.timeframe for result in swing_results
    } == {"1d"}


def test_insufficient_history_is_reported():
    prices = np.linspace(100, 105, 14)

    results = scan_ticker(
        "TEST",
        make_datasets(prices, prices),
    )

    assert all(
        result.status == SetupStatus.INSUFFICIENT_DATA
        for result in results
    )


def test_results_include_indicator_values_when_available():
    prices = np.linspace(100, 120, 100)

    results = scan_ticker(
        "TEST",
        make_datasets(prices, prices),
    )

    assert all(result.rsi is not None for result in results)
    assert all(result.k is not None for result in results)
    assert all(result.d is not None for result in results)
    assert all(result.j is not None for result in results)


def test_no_setup_when_rsi_is_outside_directional_zone():
    prices = np.linspace(100, 150, 100)

    results = scan_ticker(
        "TEST",
        make_datasets(prices, prices),
    )

    bearish = [
        result for result in results
        if result.direction == Direction.BEARISH
    ]

    assert all(
        result.status == SetupStatus.NO_SETUP
        for result in bearish
    )


def test_invalid_ticker_rejected():
    prices = np.linspace(100, 120, 100)

    with pytest.raises(ValueError, match="Ticker"):
        scan_ticker(
            "",
            make_datasets(prices, prices),
        )


def test_missing_style_dataset_rejected():
    prices = np.linspace(100, 120, 100)

    datasets = {
        TradeStyle.SHORT_TERM: make_ohlc(prices),
    }

    with pytest.raises(ValueError, match="Datasets"):
        scan_ticker("TEST", datasets)


def test_missing_ohlc_column_rejected():
    prices = np.linspace(100, 120, 100)

    datasets = make_datasets(prices, prices)
    datasets[TradeStyle.SHORT_TERM] = pd.DataFrame(
        {"close": prices}
    )

    with pytest.raises(ValueError, match="requires high"):
        scan_ticker("TEST", datasets)


def test_invalid_profile_rejected():
    with pytest.raises(ValueError, match="RSI period"):
        ScanProfile(
            style=TradeStyle.SHORT_TERM,
            timeframe="5m",
            rsi_period=1,
        )


def test_default_profiles_cover_both_styles():
    assert set(DEFAULT_PROFILES) == {
        TradeStyle.SHORT_TERM,
        TradeStyle.SWING,
    }


def test_invalid_prices_are_rejected():
    prices = np.linspace(100, 120, 100)
    datasets = make_datasets(prices, prices)
    datasets[TradeStyle.SHORT_TERM].loc[50, "close"] = np.nan

    with pytest.raises(ValueError):
        scan_ticker("TEST", datasets)



@pytest.mark.parametrize(
    ("rsi_value", "direction", "k_values", "d_values", "cross_column"),
    [
        (40.0, Direction.BULLISH, [30.0, 35.0, 34.0], [32.0, 33.0, 36.0], "BULLISH_CROSS"),
        (60.0, Direction.BEARISH, [70.0, 65.0, 66.0], [68.0, 67.0, 64.0], "BEARISH_CROSS"),
    ],
)
def test_recent_kdj_cross_must_remain_aligned(
    monkeypatch,
    rsi_value,
    direction,
    k_values,
    d_values,
    cross_column,
):
    import scangrok.scanner.dual_style_engine as engine

    prices = np.linspace(100, 110, 40)
    datasets = make_datasets(prices, prices)
    index = datasets[TradeStyle.SHORT_TERM].index

    def fake_rsi(close, period):
        return pd.Series(rsi_value, index=close.index)

    def fake_kdj(high, low, close, period, k_smoothing, d_smoothing):
        kdj = pd.DataFrame(
            {
                "K": np.linspace(k_values[0], k_values[-1], len(close)),
                "D": np.linspace(d_values[0], d_values[-1], len(close)),
                "J": np.linspace(k_values[0], k_values[-1], len(close)),
                "BULLISH_CROSS": False,
                "BEARISH_CROSS": False,
            },
            index=close.index,
        )
        kdj.loc[index[-2], cross_column] = True
        kdj.loc[index[-1], "K"] = k_values[-1]
        kdj.loc[index[-1], "D"] = d_values[-1]
        return kdj

    monkeypatch.setattr(engine, "calculate_rsi", fake_rsi)
    monkeypatch.setattr(engine, "calculate_kdj", fake_kdj)

    results = scan_ticker("TEST", datasets)
    directional = [
        result for result in results
        if result.direction == direction
    ]

    assert len(directional) == 2
    assert all(result.status == SetupStatus.WATCHLIST for result in directional)
    assert all(result.crossover_recent is False for result in directional)
    assert all("crossover has reversed" in result.reason for result in directional)


def test_trade_plan_uses_completed_candle_and_calculates_directional_levels():
    from scangrok.scanner.trade_plan import build_underlying_price_plan
    frame = pd.DataFrame({
        "high": [11.0] * 15 + [12.0, 99.0],
        "low": [9.0] * 15 + [10.0, 1.0],
        "close": [10.0] * 15 + [11.0, 50.0],
    })
    bullish = build_underlying_price_plan(frame, "BULLISH")
    bearish = build_underlying_price_plan(frame, "BEARISH")
    assert bullish is not None and bearish is not None
    assert bullish["signal_bar_high"] == 12.0
    assert bullish["signal_bar_low"] == 10.0
    assert bullish["entry_trigger"] == 12.0
    assert bullish["stop_loss"] < 10.0
    assert bullish["target"] > bullish["entry_trigger"]
    assert bearish["entry_trigger"] == 10.0
    assert bearish["stop_loss"] > 12.0
    assert bearish["target"] < bearish["entry_trigger"]
    assert "newest provider candle excluded" in bullish["calculation_basis"]


def test_scan_watchlist_attaches_spy_and_stock_strategy_policy():
    from scangrok.scanner.multi_ticker_engine import scan_watchlist

    rising = np.linspace(80.0, 120.0, 80)
    daily = make_ohlc(rising)
    intraday = make_ohlc(np.linspace(100.0, 110.0, 100))
    batch = scan_watchlist(
        {"AAPL": {
            TradeStyle.SHORT_TERM: intraday,
            TradeStyle.SWING: daily,
        }},
        spy_daily_data=daily,
    )
    assert all(result.strategy_policy is not None for result in batch.results)
    assert all(
        result.strategy_policy["status"] == "APPROVED_DIRECTIONAL"
        for result in batch.results
    )
