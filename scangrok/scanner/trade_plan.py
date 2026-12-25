"""Underlying-price trade levels derived from conservative completed candles."""
from __future__ import annotations
from typing import Any
import numpy as np
import pandas as pd

def build_underlying_price_plan(data: pd.DataFrame, direction: str, *, atr_period: int = 14, atr_buffer: float = 0.5, reward_risk: float = 2.0) -> dict[str, Any] | None:
    """Use the latest safely closed candle; exclude newest provider candle."""
    if direction not in {"BULLISH", "BEARISH"}:
        raise ValueError("direction must be BULLISH or BEARISH.")
    if atr_period < 2 or atr_buffer <= 0 or reward_risk <= 0:
        raise ValueError("ATR and reward/risk settings must be positive.")
    if not {"high", "low", "close"}.issubset(data.columns) or len(data) < atr_period + 2:
        return None
    completed = data.iloc[:-1].copy()
    values = completed[["high", "low", "close"]].astype(float)
    if not np.isfinite(values.to_numpy()).all():
        return None
    high, low, close = values["high"], values["low"], values["close"]
    prev = close.shift(1)
    tr = pd.concat([(high-low), (high-prev).abs(), (low-prev).abs()], axis=1).max(axis=1)
    atr = float(tr.tail(atr_period).mean())
    if not np.isfinite(atr) or atr <= 0:
        return None
    signal = values.iloc[-1]
    signal_high, signal_low = float(signal["high"]), float(signal["low"])
    buffer_value = atr * atr_buffer
    if direction == "BULLISH":
        entry, stop = signal_high, signal_low-buffer_value
        trigger = "Underlying price breaks above the latest completed signal-candle high."
        invalidation = "Underlying price reaches the signal-candle low minus the ATR buffer."
        target = entry + reward_risk * (entry-stop)
    else:
        entry, stop = signal_low, signal_high+buffer_value
        trigger = "Underlying price breaks below the latest completed signal-candle low."
        invalidation = "Underlying price reaches the signal-candle high plus the ATR buffer."
        target = entry - reward_risk * (stop-entry)
    risk = abs(entry-stop)
    if risk <= 0 or target <= 0:
        return None
    lookback = values.tail(20)
    return {
        "reference_close": float(close.iloc[-1]), "signal_bar_timestamp": str(completed.index[-1]),
        "signal_bar_high": signal_high, "signal_bar_low": signal_low, "atr": atr,
        "atr_period": atr_period, "atr_buffer_multiple": atr_buffer,
        "support_20_bar": float(lookback["low"].min()),
        "resistance_20_bar": float(lookback["high"].max()),
        "entry_trigger": entry, "stop_loss": stop, "target": target,
        "risk_per_share": risk, "reward_risk_ratio": reward_risk,
        "entry_rule": trigger, "invalidation_rule": invalidation,
        "calculation_basis": "Latest completed candle; newest provider candle excluded conservatively.",
    }
