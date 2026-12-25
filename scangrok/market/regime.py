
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



def calculate_adx(data: pd.DataFrame, period: int = 14) -> float | None:
    """Return the latest Wilder ADX value from OHLC bars, or None if unavailable."""
    if period < 2:
        raise ValueError("ADX period must be at least 2.")
    required = {"high", "low", "close"}
    if not required.issubset(data.columns) or len(data) < period * 2 + 1:
        return None
    prices = data[["high", "low", "close"]].astype(float)
    if not np.isfinite(prices.to_numpy()).all():
        return None
    high, low, close = prices["high"], prices["low"], prices["close"]
    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = up_move.where((up_move > down_move) & (up_move > 0), 0.0)
    minus_dm = down_move.where((down_move > up_move) & (down_move > 0), 0.0)
    previous_close = close.shift(1)
    true_range = pd.concat(
        [(high - low), (high - previous_close).abs(), (low - previous_close).abs()],
        axis=1,
    ).max(axis=1)
    smoothing = lambda series: series.ewm(  # noqa: E731
        alpha=1 / period, adjust=False, min_periods=period
    ).mean()
    atr = smoothing(true_range)
    plus_di = 100 * smoothing(plus_dm) / atr.replace(0, np.nan)
    minus_di = 100 * smoothing(minus_dm) / atr.replace(0, np.nan)
    denominator = (plus_di + minus_di).replace(0, np.nan)
    dx = 100 * (plus_di - minus_di).abs() / denominator
    adx = dx.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    value = adx.iloc[-1]
    return float(value) if pd.notna(value) and np.isfinite(value) else None


def classify_vix_regime(
    data: pd.DataFrame | None,
    *,
    high_level: float = 25.0,
    extreme_level: float = 35.0,
    daily_spike_pct: float = 10.0,
    five_day_spike_pct: float = 20.0,
    last_bar_incomplete: bool = False,
) -> dict[str, object]:
    """Classify VIX level and short-term acceleration using completed daily closes."""
    if data is None or "close" not in data:
        return {"status": "PENDING_VIX_DATA", "regime": "UNKNOWN",
                "reason": "VIX daily history is unavailable."}
    closes = pd.to_numeric(data["close"], errors="coerce").dropna()
    if last_bar_incomplete and len(closes):
        closes = closes.iloc[:-1]
    if len(closes) < 6 or not np.isfinite(closes.to_numpy(dtype=float)).all():
        return {"status": "PENDING_VIX_DATA", "regime": "UNKNOWN",
                "reason": "At least six valid completed VIX closes are required."}
    values = closes.to_numpy(dtype=float)
    if np.any(values <= 0):
        return {"status": "PENDING_VIX_DATA", "regime": "UNKNOWN",
                "reason": "VIX history contains invalid non-positive values."}
    level = float(values[-1])
    daily_change = (values[-1] / values[-2] - 1.0) * 100.0
    five_day_change = (values[-1] / values[-6] - 1.0) * 100.0
    spike = daily_change >= daily_spike_pct or five_day_change >= five_day_spike_pct
    regime = ("EXTREME" if level >= extreme_level else
              "HIGH" if level >= high_level else
              "NORMAL" if level >= 15.0 else "LOW")
    return {
        "status": "AVAILABLE", "regime": regime, "level": level,
        "daily_change_pct": daily_change, "five_day_change_pct": five_day_change,
        "volatility_spike": bool(spike),
        "premium_selling_permitted_by_vix": regime not in {"HIGH", "EXTREME"} and not spike,
        "reason": (
            "VIX level or recent acceleration is elevated; premium-selling structures are blocked."
            if regime in {"HIGH", "EXTREME"} or spike
            else "VIX level and recent changes do not trigger the volatility block."
        ),
    }
