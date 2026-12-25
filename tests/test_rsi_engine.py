
import numpy as np
import pandas as pd
import pytest

from scangrok.scanner.rsi_engine import (
    RSISignal,
    calculate_rsi,
    classify_rsi,
)


def test_rsi_returns_valid_range():
    prices = pd.Series(np.linspace(100, 150, 50))
    result = calculate_rsi(prices)

    valid = result.dropna()

    assert not valid.empty
    assert valid.between(0, 100).all()


def test_rsi_all_gains():
    prices = pd.Series(range(100, 130))
    result = calculate_rsi(prices)

    assert result.iloc[-1] == 100.0


def test_rsi_all_losses():
    prices = pd.Series(range(130, 100, -1))
    result = calculate_rsi(prices)

    assert result.iloc[-1] == 0.0


def test_rsi_flat_prices():
    prices = pd.Series([100.0] * 30)
    result = calculate_rsi(prices)

    assert result.iloc[-1] == 50.0


def test_insufficient_history():
    prices = pd.Series([100, 101, 102])
    result = calculate_rsi(prices, period=14)

    assert result.isna().all()


def test_missing_price_rejected():
    prices = pd.Series([100, 101, np.nan, 103])

    with pytest.raises(ValueError):
        calculate_rsi(prices)


def test_bullish_rsi_boundaries():
    assert classify_rsi(30, "bullish") == RSISignal.BULLISH
    assert classify_rsi(47.99, "bullish") == RSISignal.BULLISH
    assert classify_rsi(48, "bullish") == RSISignal.NEUTRAL
    assert classify_rsi(52, "bullish") == RSISignal.NEUTRAL
    assert classify_rsi(29, "bullish") == RSISignal.NEUTRAL
    assert classify_rsi(53, "bullish") == RSISignal.NEUTRAL


def test_bearish_rsi_boundaries():
    assert classify_rsi(52.01, "bearish") == RSISignal.BEARISH
    assert classify_rsi(70, "bearish") == RSISignal.BEARISH
    assert classify_rsi(48, "bearish") == RSISignal.NEUTRAL
    assert classify_rsi(52, "bearish") == RSISignal.NEUTRAL
    assert classify_rsi(47, "bearish") == RSISignal.NEUTRAL
    assert classify_rsi(71, "bearish") == RSISignal.NEUTRAL


def test_rsi_overlap_is_neutral_for_both_directions():
    for rsi in (48, 49, 50, 51, 52):
        assert classify_rsi(rsi, "bullish") == RSISignal.NEUTRAL
        assert classify_rsi(rsi, "bearish") == RSISignal.NEUTRAL


def test_invalid_direction():
    with pytest.raises(ValueError):
        classify_rsi(45, "sideways")
