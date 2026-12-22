
"""Deterministic market trend and volatility regime detection."""

from dataclasses import dataclass
from enum import StrEnum

import numpy as np
import pandas as pd


class TrendRegime(StrEnum):
    BULLISH_TREND = "BULLISH_TREND"
    BEARISH_TREND = "BEARISH_TREND"
    SIDEWAYS = "SIDEWAYS"
    INSUFFICIENT_DATA = "INSUFFICIENT_DATA"


class VolatilityRegime(StrEnum):
    LOW = "LOW"
    NORMAL = "NORMAL"
    HIGH = "HIGH"
    INSUFFICIENT_DATA = "INSUFFICIENT_DATA"


@dataclass(frozen=True)
class MarketRegime:
    trend: TrendRegime
    volatility: VolatilityRegime
    ema_fast: float | None
    ema_slow: float | None
    ema_slope_pct: float | None
    atr: float | None
    atr_pct: float | None
    bars: int


def detect_market_regime(
    data: pd.DataFrame,
    fast_period: int = 20,
    slow_period: int = 50,
    slope_lookback: int = 5,
    atr_period: int = 14,
    trend_slope_threshold_pct: float = 0.05,
    low_volatility_pct: float = 0.8,
    high_volatility_pct: float = 2.0,
) -> MarketRegime:
    """Classify market trend and volatility using OHLC data.

    EMA slope is measured as percentage change over the lookback.
    ATR percentage is ATR divided by the latest closing price.

    All thresholds are configurable and expressed in percentage points.
    """

    if fast_period < 2 or slow_period < 2:
        raise ValueError("EMA periods must be at least 2.")

    if fast_period >= slow_period:
        raise ValueError("fast_period must be smaller than slow_period.")

    if slope_lookback < 1 or atr_period < 1:
        raise ValueError("Lookback and ATR periods must be positive.")

    thresholds = (
        trend_slope_threshold_pct,
        low_volatility_pct,
        high_volatility_pct,
    )

    if not all(np.isfinite(value) for value in thresholds):
        raise ValueError("Thresholds must be finite.")

    if trend_slope_threshold_pct < 0:
        raise ValueError("Trend slope threshold cannot be negative.")

    if low_volatility_pct < 0:
        raise ValueError("Low volatility threshold cannot be negative.")

    if high_volatility_pct <= low_volatility_pct:
        raise ValueError(
            "High volatility threshold must exceed low volatility threshold."
        )

    required_columns = {"high", "low", "close"}

    if not required_columns.issubset(data.columns):
        missing = sorted(required_columns - set(data.columns))
        raise ValueError(f"Missing required OHLC columns: {missing}")

    prices = data[["high", "low", "close"]].astype(float)

    if not np.isfinite(prices.to_numpy()).all():
        raise ValueError("OHLC data must not contain missing or infinite values.")

    if (prices["close"] <= 0).any():
        raise ValueError("Closing prices must be positive.")

    if (prices["high"] < prices["low"]).any():
        raise ValueError("High price cannot be below low price.")

    if (
        (prices["high"] < prices["close"])
        | (prices["low"] > prices["close"])
    ).any():
        raise ValueError("Close must be between high and low.")

    bars = len(prices)
    minimum_bars = max(slow_period, atr_period) + slope_lookback

    if bars < minimum_bars:
        return MarketRegime(
            trend=TrendRegime.INSUFFICIENT_DATA,
            volatility=VolatilityRegime.INSUFFICIENT_DATA,
            ema_fast=None,
            ema_slow=None,
            ema_slope_pct=None,
            atr=None,
            atr_pct=None,
            bars=bars,
        )

    close = prices["close"]

    fast_ema = close.ewm(
        span=fast_period,
        adjust=False,
    ).mean()

    slow_ema = close.ewm(
        span=slow_period,
        adjust=False,
    ).mean()

    previous_fast_ema = fast_ema.iloc[-1 - slope_lookback]

    ema_slope_pct = (
        (fast_ema.iloc[-1] / previous_fast_ema) - 1
    ) * 100

    latest_fast = float(fast_ema.iloc[-1])
    latest_slow = float(slow_ema.iloc[-1])
    ema_slope_pct = float(ema_slope_pct)

    if (
        latest_fast > latest_slow
        and ema_slope_pct > trend_slope_threshold_pct
    ):
        trend = TrendRegime.BULLISH_TREND
    elif (
        latest_fast < latest_slow
        and ema_slope_pct < -trend_slope_threshold_pct
    ):
        trend = TrendRegime.BEARISH_TREND
    else:
        trend = TrendRegime.SIDEWAYS

    previous_close = close.shift(1)

    true_range = pd.concat(
        [
            prices["high"] - prices["low"],
            (prices["high"] - previous_close).abs(),
            (prices["low"] - previous_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = float(true_range.rolling(atr_period).mean().iloc[-1])
    latest_close = float(close.iloc[-1])
    atr_pct = (atr / latest_close) * 100

    if atr_pct < low_volatility_pct:
        volatility = VolatilityRegime.LOW
    elif atr_pct >= high_volatility_pct:
        volatility = VolatilityRegime.HIGH
    else:
        volatility = VolatilityRegime.NORMAL

    return MarketRegime(
        trend=trend,
        volatility=volatility,
        ema_fast=latest_fast,
        ema_slow=latest_slow,
        ema_slope_pct=ema_slope_pct,
        atr=atr,
        atr_pct=atr_pct,
        bars=bars,
    )
