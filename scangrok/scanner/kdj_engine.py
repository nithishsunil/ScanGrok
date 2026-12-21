
"""ScanGrok KDJ indicator engine."""

import numpy as np
import pandas as pd


def calculate_kdj(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    period: int = 9,
    k_smoothing: int = 3,
    d_smoothing: int = 3,
) -> pd.DataFrame:
    """Calculate RSV, K, D and J using recursive smoothing."""

    if min(period, k_smoothing, d_smoothing) < 1:
        raise ValueError("All KDJ periods must be positive.")

    high = pd.to_numeric(high, errors="coerce").astype(float)
    low = pd.to_numeric(low, errors="coerce").astype(float)
    close = pd.to_numeric(close, errors="coerce").astype(float)

    if not (high.index.equals(low.index) and high.index.equals(close.index)):
        raise ValueError("OHLC series must have matching indexes.")

    if not (len(high) == len(low) == len(close)):
        raise ValueError("OHLC series must have matching lengths.")

    values = np.column_stack([
        high.to_numpy(),
        low.to_numpy(),
        close.to_numpy()
    ])

    if not np.isfinite(values).all():
        raise ValueError("OHLC data contains missing or invalid values.")

    if ((high < low) | (close > high) | (close < low)).any():
        raise ValueError("Invalid OHLC price relationship.")

    lowest = low.rolling(period, min_periods=period).min()
    highest = high.rolling(period, min_periods=period).max()

    price_range = highest - lowest

    rsv = (
        (close - lowest) / price_range.replace(0, np.nan)
    ) * 100

    # Flat range: neutral RSV.
    rsv = rsv.mask(price_range == 0, 50.0)

    k_values = np.full(len(close), np.nan)
    d_values = np.full(len(close), np.nan)

    previous_k = 50.0
    previous_d = 50.0

    for i, current_rsv in enumerate(rsv.to_numpy()):

        if not np.isfinite(current_rsv):
            continue

        current_k = (
            (k_smoothing - 1) * previous_k + current_rsv
        ) / k_smoothing

        current_d = (
            (d_smoothing - 1) * previous_d + current_k
        ) / d_smoothing

        k_values[i] = current_k
        d_values[i] = current_d

        previous_k = current_k
        previous_d = current_d

    j_values = 3 * k_values - 2 * d_values

    result = pd.DataFrame(
        {
            "RSV": rsv,
            "K": k_values,
            "D": d_values,
            "J": j_values,
        },
        index=close.index,
    )

    previous_k_series = result["K"].shift(1)
    previous_d_series = result["D"].shift(1)

    result["BULLISH_CROSS"] = (
        (result["K"] > result["D"])
        & (previous_k_series <= previous_d_series)
    ).fillna(False)

    result["BEARISH_CROSS"] = (
        (result["K"] < result["D"])
        & (previous_k_series >= previous_d_series)
    ).fillna(False)

    return result
