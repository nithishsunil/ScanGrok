"""Deterministic SPY + underlying-stock regime and option-strategy policy gate."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from scangrok.market.regime import calculate_adx, classify_vix_regime


def classify_market_regime(
    data: pd.DataFrame | None,
    *,
    min_bars: int = 55,
    trend_return_pct: float = 0.04,
    trend_spread_pct: float = 0.015,
    range_return_pct: float = 0.02,
    range_spread_pct: float = 0.01,
    last_bar_incomplete: bool = True,
    adx_period: int = 14,
    adx_strong_trend_min: float = 25.0,
    adx_weak_trend_max: float = 20.0,
) -> dict[str, Any]:
    """Classify completed daily OHLC closes as BULLISH, BEARISH, RANGE, MIXED or UNKNOWN."""
    if data is None or not isinstance(data, pd.DataFrame) or "close" not in data:
        return {"regime": "UNKNOWN", "reason": "Daily OHLC data is unavailable."}
    source = data.iloc[:-1] if last_bar_incomplete else data
    closes = pd.to_numeric(source["close"], errors="coerce").dropna()
    if len(closes) < min_bars:
        return {
            "regime": "UNKNOWN",
            "reason": f"Need at least {min_bars} completed daily bars; received {len(closes)}.",
        }
    values = closes.to_numpy(dtype=float)
    if not np.isfinite(values).all() or np.any(values <= 0):
        return {"regime": "UNKNOWN", "reason": "Daily close history contains invalid values."}
    last = float(values[-1])
    adx = calculate_adx(source.loc[closes.index], period=adx_period) if {"high", "low"}.issubset(source.columns) else None
    sma20 = float(np.mean(values[-20:]))
    sma50 = float(np.mean(values[-50:]))
    return20 = last / float(values[-21]) - 1.0
    spread = sma20 / sma50 - 1.0
    if return20 >= trend_return_pct and spread >= trend_spread_pct and last > sma20 > sma50:
        regime = "BULLISH"
        if adx is None or adx < adx_strong_trend_min:
            regime = "MIXED"
        reason = "Positive 20-session return, bullish SMA20/SMA50 alignment and price above both averages."
    elif return20 <= -trend_return_pct and spread <= -trend_spread_pct and last < sma20 < sma50:
        regime = "BEARISH"
        if adx is None or adx < adx_strong_trend_min:
            regime = "MIXED"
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
        "adx_14": adx,
        "adx_strength": (
            "STRONG" if adx is not None and adx >= adx_strong_trend_min
            else "WEAK" if adx is not None and adx < adx_weak_trend_max
            else "TRANSITION" if adx is not None
            else "UNAVAILABLE"
        ),
    }


def evaluate_strategy_policy(
    spy_daily: pd.DataFrame | None,
    stock_daily: pd.DataFrame | None,
    direction: str,
    *,
    settings: Mapping[str, Any] | None = None,
    vix_daily: pd.DataFrame | None = None,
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
    adx_config = config.get("adx", {})
    vix_config = config.get("vix", {})
    adx_config = adx_config if isinstance(adx_config, Mapping) else {}
    vix_config = vix_config if isinstance(vix_config, Mapping) else {}
    thresholds = {
        "min_bars": int(config.get("min_bars", 55)),
        "trend_return_pct": float(config.get("trend_return_pct", 0.04)),
        "trend_spread_pct": float(config.get("trend_spread_pct", 0.015)),
        "range_return_pct": float(config.get("range_return_pct", 0.02)),
        "range_spread_pct": float(config.get("range_spread_pct", 0.01)),
        "last_bar_incomplete": bool(config.get("last_bar_incomplete", True)),
        "adx_period": int(adx_config.get("period", 14)),
        "adx_strong_trend_min": float(adx_config.get("strong_trend_min", 25.0)),
        "adx_weak_trend_max": float(adx_config.get("weak_trend_max", 20.0)),
    }
    spy = classify_market_regime(spy_daily, **thresholds)
    stock = classify_market_regime(stock_daily, **thresholds)
    vix = classify_vix_regime(
        vix_daily,
        high_level=float(vix_config.get("high_level", 25.0)),
        extreme_level=float(vix_config.get("extreme_level", 35.0)),
        daily_spike_pct=float(vix_config.get("daily_spike_pct", 10.0)),
        five_day_spike_pct=float(vix_config.get("five_day_spike_pct", 20.0)),
        last_bar_incomplete=bool(vix_config.get("last_bar_incomplete", True)),
    )
    spy_regime, stock_regime = spy["regime"], stock["regime"]
    allowed: list[str] = []
    blocked = ["NAKED_SHORT_CALL", "NAKED_SHORT_PUT"]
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
    if status == "APPROVED_DIRECTIONAL":
        blocked.extend(["IRON_CONDOR", "IRON_BUTTERFLY", "DEFINED_RISK_CREDIT_SPREAD"])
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
    if status not in {"APPROVED_DIRECTIONAL", "APPROVED_NEUTRAL"}:
        blocked.extend([
            "IRON_CONDOR", "IRON_BUTTERFLY",
            "LONG_CALL", "LONG_PUT", "BULL_CALL_DEBIT_SPREAD",
            "BEAR_PUT_DEBIT_SPREAD", "BULL_PUT_CREDIT_SPREAD",
            "BEAR_CALL_CREDIT_SPREAD", "DEFINED_RISK_CREDIT_SPREAD",
        ])
    premium_selling_candidates = {
        "BULL_PUT_CREDIT_SPREAD", "BEAR_CALL_CREDIT_SPREAD",
        "IRON_CONDOR", "IRON_BUTTERFLY", "DEFINED_RISK_CREDIT_SPREAD",
    }
    # Public's current option-chain IV is not a historical per-underlying IV
    # series. Until that history is verified, no premium-selling structure is
    # eligible, even when VIX is calm.
    iv_rank_available = False
    vix_permits_premium_selling = (
        vix.get("status") == "AVAILABLE"
        and bool(vix.get("premium_selling_permitted_by_vix", False))
    )
    premium_selling_blocked = not vix_permits_premium_selling or not iv_rank_available
    if premium_selling_blocked:
        allowed = [item for item in allowed if item not in premium_selling_candidates]
        blocked.extend(sorted(premium_selling_candidates))
        if vix.get("status") != "AVAILABLE":
            reasons.append("VIX context is unavailable; all premium-selling structures fail closed.")
        elif not vix_permits_premium_selling:
            reasons.append(str(vix.get("reason")))
        if not iv_rank_available:
            reasons.append("Historical per-underlying IV Rank is unavailable; premium-selling structures remain pending.")
        if status == "APPROVED_NEUTRAL":
            status = (
                "PENDING_VIX_DATA" if vix.get("status") != "AVAILABLE"
                else "PENDING_IV_HISTORY"
            )
    pending_data_strategies = sorted(
        premium_selling_candidates if premium_selling_blocked else set()
    )
    return {
        "status": status,
        "spy_regime": spy,
        "stock_regime": stock,
        "combined_regime": f"SPY_{spy_regime}__STOCK_{stock_regime}",
        "allowed_strategies": allowed,
        "blocked_strategies": list(dict.fromkeys(blocked)),
        "selector_supported_strategies": ["BULL_CALL_DEBIT_SPREAD", "BEAR_PUT_DEBIT_SPREAD"],
        "market_volatility": vix,
        "options_volatility": {
            "status": "PENDING_IV_HISTORY",
            "iv_rank": None,
            "reason": "Historical per-underlying implied-volatility series is not yet integrated; premium-selling strategies remain pending.",
        },
        "pending_data_strategies": sorted(set(pending_data_strategies) | (premium_selling_candidates if vix_blocked else set())),
        "pending_engine_strategies": [
            strategy for strategy in allowed
            if strategy not in {"BULL_CALL_DEBIT_SPREAD", "BEAR_PUT_DEBIT_SPREAD"}
        ],
        "reason": " ".join(reasons),
        "direction": direction,
        "policy_version": "1.0",
    }
