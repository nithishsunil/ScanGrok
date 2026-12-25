"""Deterministic SPY + underlying-stock regime and option-strategy policy gate."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd


def classify_market_regime(
    data: pd.DataFrame | None,
    *,
    min_bars: int = 55,
    trend_return_pct: float = 0.04,
    trend_spread_pct: float = 0.015,
    range_return_pct: float = 0.02,
    range_spread_pct: float = 0.01,
) -> dict[str, Any]:
    """Classify completed daily OHLC closes as BULLISH, BEARISH, RANGE, MIXED or UNKNOWN."""
    if data is None or not isinstance(data, pd.DataFrame) or "close" not in data:
        return {"regime": "UNKNOWN", "reason": "Daily OHLC data is unavailable."}
    closes = pd.to_numeric(data["close"], errors="coerce").dropna().iloc[:-1]
    if len(closes) < min_bars:
        return {
            "regime": "UNKNOWN",
            "reason": f"Need at least {min_bars} completed daily bars; received {len(closes)}.",
        }
    values = closes.to_numpy(dtype=float)
    if not np.isfinite(values).all() or np.any(values <= 0):
        return {"regime": "UNKNOWN", "reason": "Daily close history contains invalid values."}
    last = float(values[-1])
    sma20 = float(np.mean(values[-20:]))
    sma50 = float(np.mean(values[-50:]))
    return20 = last / float(values[-21]) - 1.0
    spread = sma20 / sma50 - 1.0
    if return20 >= trend_return_pct and spread >= trend_spread_pct and last > sma20 > sma50:
        regime = "BULLISH"
        reason = "Positive 20-session return, bullish SMA20/SMA50 alignment and price above both averages."
    elif return20 <= -trend_return_pct and spread <= -trend_spread_pct and last < sma20 < sma50:
        regime = "BEARISH"
        reason = "Negative 20-session return, bearish SMA20/SMA50 alignment and price below both averages."
    elif abs(return20) <= range_return_pct and abs(spread) <= range_spread_pct:
        regime = "RANGE"
        reason = "20-session return and SMA20/SMA50 separation are both inside configured range thresholds."
    else:
        regime = "MIXED"
        reason = "Trend and range criteria are not aligned; regime is mixed."
    return {
        "regime": regime,
        "reason": reason,
        "last_close": last,
        "sma20": sma20,
        "sma50": sma50,
        "return_20_sessions_pct": return20 * 100.0,
        "sma_spread_pct": spread * 100.0,
        "bars_used": len(values),
    }


def evaluate_strategy_policy(
    spy_daily: pd.DataFrame | None,
    stock_daily: pd.DataFrame | None,
    direction: str,
    *,
    settings: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Fail-closed strategy permissions using both SPY and stock daily regimes."""
    if direction not in {"BULLISH", "BEARISH"}:
        raise ValueError("direction must be BULLISH or BEARISH.")
    config = settings or {}
    if config.get("enabled", True) is not True:
        return {
            "status": "POLICY_DISABLED", "spy_regime": {"regime": "UNKNOWN", "reason": "Policy disabled."},
            "stock_regime": {"regime": "UNKNOWN", "reason": "Policy disabled."},
            "combined_regime": "POLICY_DISABLED", "allowed_strategies": [],
            "blocked_strategies": ["ALL"], "selector_supported_strategies": [],
            "pending_engine_strategies": [], "reason": "Strategy policy is disabled; no options strategy is approved.",
            "direction": direction, "policy_version": "1.0",
        }
    thresholds = {
        "min_bars": int(config.get("min_bars", 55)),
        "trend_return_pct": float(config.get("trend_return_pct", 0.04)),
        "trend_spread_pct": float(config.get("trend_spread_pct", 0.015)),
        "range_return_pct": float(config.get("range_return_pct", 0.02)),
        "range_spread_pct": float(config.get("range_spread_pct", 0.01)),
    }
    spy = classify_market_regime(spy_daily, **thresholds)
    stock = classify_market_regime(stock_daily, **thresholds)
    spy_regime, stock_regime = spy["regime"], stock["regime"]
    allowed: list[str] = []
    blocked = [
        "IRON_CONDOR",
        "IRON_BUTTERFLY",
        "NAKED_SHORT_CALL",
        "NAKED_SHORT_PUT",
    ]
    reasons: list[str] = []
    status = "BLOCKED"
    if "UNKNOWN" in {spy_regime, stock_regime}:
        status = "PENDING_MARKET_REGIME"
        reasons.append("Both SPY and stock regimes must be available; missing data fails closed.")
    elif "MIXED" in {spy_regime, stock_regime}:
        status = "WAIT"
        reasons.append("SPY or stock regime is mixed; no strategy is approved.")
    elif spy_regime in {"BULLISH", "BEARISH"} and stock_regime in {"BULLISH", "BEARISH"} and spy_regime != stock_regime:
        status = "WAIT"
        reasons.append("SPY and stock trends conflict; no strategy is approved.")
    elif stock_regime in {"BULLISH", "BEARISH"}:
        prefix = "BULL" if stock_regime == "BULLISH" else "BEAR"
        allowed = (
            ["LONG_CALL", "BULL_CALL_DEBIT_SPREAD", "BULL_PUT_CREDIT_SPREAD"]
            if prefix == "BULL"
            else ["LONG_PUT", "BEAR_PUT_DEBIT_SPREAD", "BEAR_CALL_CREDIT_SPREAD"]
        )
        reasons.append(f"Stock has a {stock_regime.lower()} trend; directional defined-risk strategies only.")
        if spy_regime == "RANGE":
            reasons.append("SPY is range-bound; stock trend controls direction.")
        else:
            reasons.append(f"SPY confirms the {spy_regime.lower()} market trend.")
        status = "APPROVED_DIRECTIONAL"
    elif spy_regime in {"BULLISH", "BEARISH"} and stock_regime == "RANGE":
        status = "WAIT"
        reasons.append("SPY is trending but this stock is range-bound; neutral premium strategies are disabled.")
    elif spy_regime == "RANGE" and stock_regime == "RANGE":
        allowed = ["IRON_CONDOR", "IRON_BUTTERFLY", "DEFINED_RISK_CREDIT_SPREAD"]
        reasons.append("Both SPY and the stock are range-bound; neutral defined-risk structures may be evaluated.")
        status = "APPROVED_NEUTRAL"
    else:
        status = "WAIT"
        reasons.append("Combined market regime does not permit a strategy.")
    if "IRON_CONDOR" not in allowed:
        blocked.append("DEFINED_RISK_CREDIT_SPREAD") if status != "APPROVED_NEUTRAL" else None
    if status == "APPROVED_NEUTRAL":
        blocked.extend([
            "LONG_CALL", "LONG_PUT", "BULL_CALL_DEBIT_SPREAD",
            "BEAR_PUT_DEBIT_SPREAD", "BULL_PUT_CREDIT_SPREAD",
            "BEAR_CALL_CREDIT_SPREAD",
        ])
    if status == "APPROVED_DIRECTIONAL":
        blocked.extend(
            item for item in [
                "LONG_CALL" if direction == "BEARISH" else "LONG_PUT",
                "BULL_CALL_DEBIT_SPREAD" if direction == "BEARISH" else "BEAR_PUT_DEBIT_SPREAD",
                "BULL_PUT_CREDIT_SPREAD" if direction == "BEARISH" else "BEAR_CALL_CREDIT_SPREAD",
            ] if item not in allowed
        )
    if status != "APPROVED_DIRECTIONAL" and status != "APPROVED_NEUTRAL":
        blocked.extend([
            "LONG_CALL", "LONG_PUT", "BULL_CALL_DEBIT_SPREAD",
            "BEAR_PUT_DEBIT_SPREAD", "BULL_PUT_CREDIT_SPREAD",
            "BEAR_CALL_CREDIT_SPREAD", "DEFINED_RISK_CREDIT_SPREAD",
        ])
    return {
        "status": status,
        "spy_regime": spy,
        "stock_regime": stock,
        "combined_regime": f"SPY_{spy_regime}__STOCK_{stock_regime}",
        "allowed_strategies": allowed,
        "blocked_strategies": list(dict.fromkeys(blocked)),
        "selector_supported_strategies": ["BULL_CALL_DEBIT_SPREAD", "BEAR_PUT_DEBIT_SPREAD"],
        "pending_engine_strategies": [
            strategy for strategy in allowed
            if strategy not in {"BULL_CALL_DEBIT_SPREAD", "BEAR_PUT_DEBIT_SPREAD"}
        ],
        "reason": " ".join(reasons),
        "direction": direction,
        "policy_version": "1.0",
    }
