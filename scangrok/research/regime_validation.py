"""Chronological walk-forward validation for daily market-regime signals.

This module is research-only: it never places orders and does not optimize
thresholds. Each decision uses data through that session's close; outcomes are
measured strictly after the decision session.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from scangrok.scanner.strategy_policy import evaluate_strategy_policy


DEFAULT_HORIZONS = (5, 10, 20)


def _daily_frame(frame: pd.DataFrame, label: str) -> pd.DataFrame:
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError(f"{label} daily history must be a non-empty DataFrame.")
    if not {"high", "low", "close"}.issubset(frame.columns):
        raise ValueError(f"{label} daily history requires high, low and close.")
    result = frame.copy()
    if not isinstance(frame.index, pd.DatetimeIndex):
        raise ValueError(f"{label} daily history requires a DatetimeIndex.")
    index = pd.DatetimeIndex(pd.to_datetime(result.index))
    if index.tz is not None:
        index = index.tz_localize(None)
    result.index = index.normalize()
    if result.index.has_duplicates:
        raise ValueError(f"{label} daily history contains duplicate session dates.")
    result = result.sort_index()
    for column in ("high", "low", "close"):
        result[column] = pd.to_numeric(result[column], errors="coerce")
    if result[["high", "low", "close"]].isna().any().any():
        raise ValueError(f"{label} daily history contains missing OHLC values.")
    if not np.isfinite(result[["high", "low", "close"]].to_numpy()).all():
        raise ValueError(f"{label} daily history contains non-finite OHLC values.")
    if (result["close"] <= 0).any() or (result["high"] < result["low"]).any():
        raise ValueError(f"{label} daily history contains invalid OHLC values.")
    return result


def _percentage_change(start: float, end: float) -> float:
    return (end / start - 1.0) * 100.0


def validate_regime_walk_forward(
    spy_daily: pd.DataFrame,
    stock_daily: pd.DataFrame,
    *,
    vix_daily: pd.DataFrame | None = None,
    settings: Mapping[str, Any] | None = None,
    horizons: Sequence[int] = DEFAULT_HORIZONS,
    min_history_sessions: int = 55,
    range_abs_return_max_pct: float = 2.0,
) -> dict[str, Any]:
    """Evaluate fixed regime thresholds chronologically against future outcomes.

    The first `min_history_sessions` are warm-up only. Remaining decisions are
    evaluated only where every requested forward horizon is available. No
    future bars enter the regime decision, and no thresholds are fitted.
    """
    if not horizons or any(
        isinstance(value, bool) or not isinstance(value, int) or value < 1
        for value in horizons
    ):
        raise ValueError("horizons must contain positive integer session counts.")
    horizon_values = tuple(sorted(set(horizons)))
    if isinstance(min_history_sessions, bool) or min_history_sessions < 55:
        raise ValueError("min_history_sessions must be at least 55.")
    if not np.isfinite(range_abs_return_max_pct) or range_abs_return_max_pct < 0:
        raise ValueError("range_abs_return_max_pct must be finite and non-negative.")

    spy = _daily_frame(spy_daily, "SPY")
    stock = _daily_frame(stock_daily, "Stock")
    vix = _daily_frame(vix_daily, "VIX") if vix_daily is not None else None
    common_dates = spy.index.intersection(stock.index).sort_values()
    if vix is not None:
        # Do not require a VIX row on every equity session; policy marks gaps pending.
        pass
    if len(common_dates) < min_history_sessions + max(horizon_values) + 1:
        raise ValueError(
            "Insufficient aligned history for warm-up and forward outcomes: "
            f"need at least {min_history_sessions + max(horizon_values) + 1} "
            f"SPY/stock sessions, received {len(common_dates)}."
        )

    policy_settings = dict(settings or {})
    policy_settings["last_bar_incomplete"] = False
    vix_settings = dict(policy_settings.get("vix", {}))
    vix_settings["last_bar_incomplete"] = False
    policy_settings["vix"] = vix_settings

    records: list[dict[str, Any]] = []
    status_counts: Counter[str] = Counter()
    vix_volatility: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    last_decision_position = len(common_dates) - max(horizon_values) - 1

    for position in range(min_history_sessions - 1, last_decision_position + 1):
        session = common_dates[position]
        spy_history = spy.loc[spy.index <= session]
        stock_history = stock.loc[stock.index <= session]
        vix_history = vix.loc[vix.index <= session] if vix is not None else None
        # The policy's direction argument describes the requested trade side.
        # Start with a neutral probe, then re-evaluate using the classified stock
        # direction so the returned allowed/blocked strategy lists are consistent.
        policy = evaluate_strategy_policy(
            spy_history,
            stock_history,
            "BULLISH",
            settings=policy_settings,
            vix_daily=vix_history,
        )
        stock_regime = str(policy["stock_regime"]["regime"])
        if stock_regime == "BEARISH":
            policy = evaluate_strategy_policy(
                spy_history,
                stock_history,
                "BEARISH",
                settings=policy_settings,
                vix_daily=vix_history,
            )
        status = str(policy["status"])
        status_counts[status] += 1
        stock_regime = str(policy["stock_regime"]["regime"])
        directional = status == "APPROVED_DIRECTIONAL" and stock_regime in {
            "BULLISH", "BEARISH"
        }
        momentum_lookback_return = _percentage_change(
            float(stock.loc[common_dates[position - 20], "close"]),
            float(stock.loc[session, "close"]),
        )
        momentum_baseline_direction = (
            "BULLISH" if momentum_lookback_return > 0
            else "BEARISH" if momentum_lookback_return < 0
            else None
        )
        sma_50 = float(stock_history["close"].tail(50).mean())
        current_close = float(stock.loc[session, "close"])
        if current_close > sma_50 and momentum_lookback_return > 0:
            stock_trend_regime = "UPTREND"
        elif current_close < sma_50 and momentum_lookback_return < 0:
            stock_trend_regime = "DOWNTREND"
        else:
            stock_trend_regime = "MIXED"
        neutral = policy["combined_regime"] == "SPY_RANGE__STOCK_RANGE"
        record: dict[str, Any] = {
            "session": session.date().isoformat(),
            "policy_status": status,
            "spy_regime": str(policy["spy_regime"]["regime"]),
            "stock_regime": stock_regime,
            "stock_trend_regime": stock_trend_regime,
            "vix_regime": str(policy["market_volatility"]["regime"]),
            "vix_status": str(policy["market_volatility"]["status"]),
            "directional_signal": directional,
            "directional_signal_direction": stock_regime if directional else None,
            "momentum_baseline_direction": momentum_baseline_direction,
            "range_signal": neutral,
            "outcomes": {},
        }
        for horizon in horizon_values:
            future_position = position + horizon
            future_return = _percentage_change(
                float(stock["close"].loc[session]),
                float(stock.loc[common_dates[future_position], "close"]),
            )
            future_spy_close = float(spy.loc[common_dates[future_position], "close"])
            spy_return = _percentage_change(
                float(spy.loc[session, "close"]),
                future_spy_close,
            )
            excess_return = future_return - spy_return
            outcome: dict[str, Any] = {
                "stock_return_pct": future_return,
                "spy_return_pct": spy_return,
                "stock_minus_spy_return_pct": excess_return,
            }
            if directional:
                direction_sign = 1.0 if stock_regime == "BULLISH" else -1.0
                signed_return = future_return * direction_sign
                signed_excess_return = excess_return * direction_sign
                outcome.update({
                    "directional_hit": signed_return > 0,
                    "directionally_signed_return_pct": signed_return,
                    "directionally_signed_excess_return_pct": signed_excess_return,
                })
            if momentum_baseline_direction is not None:
                baseline_signed_return = future_return * (
                    1.0 if momentum_baseline_direction == "BULLISH" else -1.0
                )
                outcome.update({
                    "momentum_baseline_hit": baseline_signed_return > 0,
                    "momentum_baseline_signed_return_pct": baseline_signed_return,
                })
            if neutral:
                outcome["range_contained"] = (
                    abs(future_return) <= range_abs_return_max_pct
                )
                outcome["absolute_return_pct"] = abs(future_return)
            record["outcomes"][str(horizon)] = outcome

            future_spy = spy.loc[
                (spy.index > session) & (spy.index <= common_dates[future_position]),
                "close",
            ]
            spy_window = pd.concat(
                [pd.Series([float(spy.loc[session, "close"])]), future_spy]
            )
            daily_returns = spy_window.pct_change().dropna()
            if len(daily_returns) >= 2 and record["vix_status"] == "AVAILABLE":
                realized_vol = float(daily_returns.std(ddof=1) * np.sqrt(252) * 100)
                vix_volatility[str(horizon)][record["vix_regime"]].append(realized_vol)
        records.append(record)

    horizon_summary: dict[str, Any] = {}
    for horizon in horizon_values:
        directional_outcomes = [
            row["outcomes"][str(horizon)]
            for row in records if row["directional_signal"]
        ]
        range_outcomes = [
            row["outcomes"][str(horizon)]
            for row in records if row["range_signal"]
        ]
        directional_count = len(directional_outcomes)
        range_count = len(range_outcomes)
        momentum_outcomes = [
            row["outcomes"][str(horizon)]
            for row in records
            if row["momentum_baseline_direction"] is not None
        ]
        matched_momentum_outcomes = [
            row["outcomes"][str(horizon)]
            for row in records
            if row["directional_signal"]
            and row["momentum_baseline_direction"] is not None
        ]
        # The policy's bullish/bearish classification uses the same 20-session
        # return sign as this momentum reference. Therefore this matched
        # momentum comparison is directionally coupled by construction, not an
        # independent test of policy value. Compare with buy-and-hold on the
        # exact same policy-signal dates for an independent directional anchor.
        matched_buy_and_hold_outcomes = [
            row["outcomes"][str(horizon)]
            for row in records if row["directional_signal"]
        ]
        matched_momentum_direction_agreements = [
            row["directional_signal_direction"] == row["momentum_baseline_direction"]
            for row in records
            if row["directional_signal"]
            and row["momentum_baseline_direction"] is not None
        ]
        directional_by_regime = {}
        for regime in ("BULLISH", "BEARISH"):
            regime_outcomes = [
                row["outcomes"][str(horizon)]
                for row in records
                if row["directional_signal_direction"] == regime
            ]
            directional_by_regime[regime] = {
                "samples": len(regime_outcomes),
                "hit_rate_pct": (
                    float(np.mean([item["directional_hit"] for item in regime_outcomes]) * 100)
                    if regime_outcomes else None
                ),
                "mean_directionally_signed_return_pct": (
                    float(np.mean([
                        item["directionally_signed_return_pct"]
                        for item in regime_outcomes
                    ])) if regime_outcomes else None
                ),
            }
        horizon_summary[str(horizon)] = {
            "directional_samples": directional_count,
            "directional_by_stock_regime": directional_by_regime,
            "momentum_baseline_samples": len(momentum_outcomes),
            "matched_momentum_baseline_samples": len(matched_momentum_outcomes),
            "matched_momentum_direction_agreement_pct": (
                float(np.mean(matched_momentum_direction_agreements) * 100)
                if matched_momentum_direction_agreements else None
            ),
            "matched_buy_and_hold_samples": len(matched_buy_and_hold_outcomes),
            "matched_buy_and_hold_hit_rate_pct": (
                float(np.mean([
                    item["stock_return_pct"] > 0
                    for item in matched_buy_and_hold_outcomes
                ]) * 100) if matched_buy_and_hold_outcomes else None
            ),
            "matched_buy_and_hold_mean_return_pct": (
                float(np.mean([
                    item["stock_return_pct"]
                    for item in matched_buy_and_hold_outcomes
                ])) if matched_buy_and_hold_outcomes else None
            ),
            "matched_momentum_baseline_hit_rate_pct": (
                float(np.mean([
                    item["momentum_baseline_hit"]
                    for item in matched_momentum_outcomes
                ]) * 100) if matched_momentum_outcomes else None
            ),
            "matched_momentum_baseline_mean_signed_return_pct": (
                float(np.mean([
                    item["momentum_baseline_signed_return_pct"]
                    for item in matched_momentum_outcomes
                ])) if matched_momentum_outcomes else None
            ),
            "momentum_baseline_hit_rate_pct": (
                float(np.mean([
                    item["momentum_baseline_hit"] for item in momentum_outcomes
                ]) * 100) if momentum_outcomes else None
            ),
            "momentum_baseline_mean_signed_return_pct": (
                float(np.mean([
                    item["momentum_baseline_signed_return_pct"]
                    for item in momentum_outcomes
                ])) if momentum_outcomes else None
            ),
            "directional_hit_rate_pct": (
                float(np.mean([item["directional_hit"] for item in directional_outcomes]) * 100)
                if directional_count else None
            ),
            "mean_directionally_signed_return_pct": (
                float(np.mean([
                    item["directionally_signed_return_pct"]
                    for item in directional_outcomes
                ])) if directional_count else None
            ),
            "range_samples": range_count,
            "range_containment_rate_pct": (
                float(np.mean([item["range_contained"] for item in range_outcomes]) * 100)
                if range_count else None
            ),
            "mean_range_absolute_return_pct": (
                float(np.mean([item["absolute_return_pct"] for item in range_outcomes]))
                if range_count else None
            ),
        }

    vix_summary = {
        horizon: {
            regime: {
                "samples": len(values),
                "mean_forward_spy_realized_volatility_pct": float(np.mean(values)),
            }
            for regime, values in sorted(regimes.items())
        }
        for horizon, regimes in sorted(vix_volatility.items())
    }
    return {
        "method": "fixed_threshold_chronological_walk_forward",
        "thresholds_fitted": False,
        "lookahead_bias_control": (
            "Each signal uses SPY, stock and VIX bars dated no later than the "
            "decision session; outcomes use only subsequent sessions."
        ),
        "baseline_comparison_notes": (
            "The matched 20-session momentum reference is directionally coupled "
            "to the policy: bullish/bearish regime classification uses the same "
            "20-session return sign. Use matched buy-and-hold metrics as the "
            "independent directional anchor on policy-signal dates."
        ),
        "warmup_sessions": min_history_sessions,
        "decision_samples": len(records),
        "first_decision_date": records[0]["session"] if records else None,
        "last_decision_date": records[-1]["session"] if records else None,
        "status_counts": dict(sorted(status_counts.items())),
        "signal_diagnostics": {
            "spy_regime_counts": dict(sorted(Counter(
                row["spy_regime"] for row in records
            ).items())),
            "stock_regime_counts": dict(sorted(Counter(
                row["stock_regime"] for row in records
            ).items())),
            "vix_regime_counts": dict(sorted(Counter(
                row["vix_regime"] for row in records
            ).items())),
            "directional_signal_counts_by_side": {
                side: sum(
                    row["directional_signal_direction"] == side for row in records
                )
                for side in ("BULLISH", "BEARISH")
            },
            "neutral_range_signal_samples": sum(
                row["range_signal"] for row in records
            ),
        },
        "horizons": horizon_summary,
        "vix_forward_realized_volatility": vix_summary,
        "observations": records,
    }
