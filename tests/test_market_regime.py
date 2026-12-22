
import numpy as np
import pandas as pd
import pytest

from scangrok.market.regime import (
    TrendRegime,
    VolatilityRegime,
    detect_market_regime,
)


def make_ohlc(closes, spread=0.5):
    close = np.asarray(closes, dtype=float)

    return pd.DataFrame(
        {
            "high": close + spread,
            "low": close - spread,
            "close": close,
        }
    )


def test_detects_bullish_trend():
    data = make_ohlc(np.linspace(100, 150, 100))

    result = detect_market_regime(data)

    assert result.trend == TrendRegime.BULLISH_TREND
    assert result.ema_fast > result.ema_slow
    assert result.ema_slope_pct > 0


def test_detects_bearish_trend():
    data = make_ohlc(np.linspace(150, 100, 100))

    result = detect_market_regime(data)

    assert result.trend == TrendRegime.BEARISH_TREND
    assert result.ema_fast < result.ema_slow
    assert result.ema_slope_pct < 0


def test_detects_sideways_market():
    closes = [100 + (0.1 if i % 2 else -0.1) for i in range(100)]
    data = make_ohlc(closes)

    result = detect_market_regime(data)

    assert result.trend == TrendRegime.SIDEWAYS


def test_detects_low_volatility():
    data = make_ohlc([100.0] * 100, spread=0.1)

    result = detect_market_regime(data)

    assert result.volatility == VolatilityRegime.LOW


def test_detects_high_volatility():
    data = make_ohlc([100.0] * 100, spread=2.0)

    result = detect_market_regime(data)

    assert result.volatility == VolatilityRegime.HIGH


def test_insufficient_history():
    data = make_ohlc(np.linspace(100, 110, 30))

    result = detect_market_regime(data)

    assert result.trend == TrendRegime.INSUFFICIENT_DATA
    assert result.volatility == VolatilityRegime.INSUFFICIENT_DATA
    assert result.ema_fast is None


def test_missing_ohlc_column_rejected():
    data = pd.DataFrame(
        {"high": [101.0], "close": [100.0]}
    )

    with pytest.raises(ValueError, match="Missing required"):
        detect_market_regime(data)


def test_missing_price_rejected():
    data = make_ohlc([100.0] * 100)
    data.loc[50, "close"] = np.nan

    with pytest.raises(ValueError, match="missing or infinite"):
        detect_market_regime(data)


def test_invalid_high_low_relationship_rejected():
    data = make_ohlc([100.0] * 100)
    data.loc[50, "high"] = 99.0
    data.loc[50, "low"] = 101.0

    with pytest.raises(ValueError, match="High price"):
        detect_market_regime(data)


def test_invalid_periods_rejected():
    data = make_ohlc([100.0] * 100)

    with pytest.raises(ValueError, match="fast_period"):
        detect_market_regime(data, fast_period=50, slow_period=20)


def test_result_contains_market_metrics():
    data = make_ohlc(np.linspace(100, 120, 100))

    result = detect_market_regime(data)

    assert result.ema_fast is not None
    assert result.ema_slow is not None
    assert result.atr is not None
    assert result.atr_pct is not None
    assert result.bars == 100
