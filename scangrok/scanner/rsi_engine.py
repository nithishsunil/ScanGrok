
"""ScanGrok RSI calculation and signal classification."""

from enum import Enum

import numpy as np
import pandas as pd


class RSISignal(str, Enum):
    BULLISH = "BULLISH"
    BEARISH = "BEARISH"
    NEUTRAL = "NEUTRAL"


def calculate_rsi(
    prices: pd.Series,
    period: int = 14,
) -> pd.Series:
    """Calculate RSI using Wilder's smoothing."""

    if period < 2:
        raise ValueError("RSI period must be at least 2.")

    if not isinstance(prices, pd.Series):
        prices = pd.Series(prices, dtype="float64")

    prices = pd.to_numeric(prices, errors="coerce").astype(float)

    if prices.isna().any():
        raise ValueError("Price series contains missing or invalid values.")

    if not np.isfinite(prices.to_numpy()).all():
        raise ValueError("Price series contains non-finite values.")

    if len(prices) <= period:
        return pd.Series(
            np.nan, index=prices.index, name="RSI"
        )

    delta = prices.diff()
    gains = delta.clip(lower=0).to_numpy()
    losses = -delta.clip(upper=0).to_numpy()

    rsi = np.full(len(prices), np.nan)

    avg_gain = gains[1:period + 1].mean()
    avg_loss = losses[1:period + 1].mean()

    def value(gain: float, loss: float) -> float:
        if gain == 0 and loss == 0:
            return 50.0
        if loss == 0:
            return 100.0
        if gain == 0:
            return 0.0
        return 100.0 - (100.0 / (1.0 + gain / loss))

    rsi[period] = value(avg_gain, avg_loss)

    for i in range(period + 1, len(prices)):
        avg_gain = (
            (avg_gain * (period - 1)) + gains[i]
        ) / period

        avg_loss = (
            (avg_loss * (period - 1)) + losses[i]
        ) / period

        rsi[i] = value(avg_gain, avg_loss)

    return pd.Series(rsi, index=prices.index, name="RSI")


def classify_rsi(
    rsi: float,
    direction: str,
) -> RSISignal:
    """Classify RSI using ScanGrok's fixed boundaries."""

    if not np.isfinite(rsi):
        return RSISignal.NEUTRAL

    direction = direction.lower()

    # The 48-52 overlap is deliberately neutral. Without this dead band,
    # the same RSI value can qualify both bullish and bearish directions.
    if direction == "bullish":
        if 30 <= rsi < 48:
            return RSISignal.BULLISH

    elif direction == "bearish":
        if 52 < rsi <= 70:
            return RSISignal.BEARISH

    else:
        raise ValueError(
            "Direction must be bullish or bearish."
        )

    return RSISignal.NEUTRAL
