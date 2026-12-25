
"""Evaluate short-term and swing setups independently."""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from enum import StrEnum

import numpy as np
import pandas as pd

from scangrok.scanner.kdj_engine import calculate_kdj
from scangrok.scanner.rsi_engine import calculate_rsi, classify_rsi
from scangrok.scanner.trade_plan import build_underlying_price_plan


class TradeStyle(StrEnum):
    SHORT_TERM = "SHORT_TERM"
    SWING = "SWING"


class Direction(StrEnum):
    BULLISH = "BULLISH"
    BEARISH = "BEARISH"


class SetupStatus(StrEnum):
    QUALIFIED = "QUALIFIED"
    WATCHLIST = "WATCHLIST"
    NO_SETUP = "NO_SETUP"
    INSUFFICIENT_DATA = "INSUFFICIENT_DATA"


@dataclass(frozen=True)
class ScanProfile:
    """Technical settings for one trading style."""

    style: TradeStyle
    timeframe: str
    rsi_period: int = 14
    kdj_period: int = 9
    k_smoothing: int = 3
    d_smoothing: int = 3
    crossover_lookback: int = 3

    def __post_init__(self):
        if self.rsi_period < 2:
            raise ValueError("RSI period must be at least 2.")

        if min(
            self.kdj_period,
            self.k_smoothing,
            self.d_smoothing,
            self.crossover_lookback,
        ) < 1:
            raise ValueError("KDJ periods and lookback must be positive.")

        if not self.timeframe.strip():
            raise ValueError("Timeframe cannot be empty.")


@dataclass(frozen=True)
class SetupResult:
    ticker: str
    style: TradeStyle
    timeframe: str
    direction: Direction
    status: SetupStatus
    rsi: float | None
    k: float | None
    d: float | None
    j: float | None
    crossover_recent: bool
    reason: str
    bars: int
    price_plan: Mapping[str, object] | None = None
    strategy_policy: Mapping[str, object] | None = None


DEFAULT_PROFILES = {
    TradeStyle.SHORT_TERM: ScanProfile(
        style=TradeStyle.SHORT_TERM,
        timeframe="5m",
        crossover_lookback=3,
    ),
    TradeStyle.SWING: ScanProfile(
        style=TradeStyle.SWING,
        timeframe="1d",
        crossover_lookback=5,
    ),
}


def _evaluate_direction(
    ticker: str,
    profile: ScanProfile,
    direction: Direction,
    rsi_value: float,
    kdj: pd.DataFrame,
    bars: int,
) -> SetupResult:
    """Evaluate one direction for one ticker and trading style."""

    rsi_signal = classify_rsi(rsi_value, direction.value.lower())

    if rsi_signal.value != direction.value:
        return SetupResult(
            ticker=ticker,
            style=profile.style,
            timeframe=profile.timeframe,
            direction=direction,
            status=SetupStatus.NO_SETUP,
            rsi=rsi_value,
            k=float(kdj["K"].iloc[-1]),
            d=float(kdj["D"].iloc[-1]),
            j=float(kdj["J"].iloc[-1]),
            crossover_recent=False,
            reason=f"RSI is outside the {direction.value.lower()} zone.",
            bars=bars,
        )

    crossover_column = (
        "BULLISH_CROSS"
        if direction == Direction.BULLISH
        else "BEARISH_CROSS"
    )

    crossover_seen = bool(
        kdj[crossover_column]
        .tail(profile.crossover_lookback)
        .any()
    )

    latest_k = float(kdj["K"].iloc[-1])
    latest_d = float(kdj["D"].iloc[-1])
    latest_j = float(kdj["J"].iloc[-1])

    # A crossover is only a confirmation while the oscillator remains
    # aligned in that direction on the latest completed bar.
    kdj_aligned = (
        latest_k > latest_d
        if direction == Direction.BULLISH
        else latest_k < latest_d
    )
    crossover_recent = crossover_seen and kdj_aligned

    if crossover_recent:
        status = SetupStatus.QUALIFIED
        reason = (
            f"RSI is in the {direction.value.lower()} zone and "
            f"KDJ has a recent, still-aligned {direction.value.lower()} crossover."
        )
    else:
        status = SetupStatus.WATCHLIST
        if crossover_seen and not kdj_aligned:
            reason = (
                f"RSI is in the {direction.value.lower()} zone, but the "
                f"recent KDJ crossover has reversed; latest KDJ is not "
                f"{direction.value.lower()} aligned."
            )
        else:
            reason = (
                f"RSI is in the {direction.value.lower()} zone, "
                "but no recent confirming KDJ crossover was found."
            )

    return SetupResult(
        ticker=ticker,
        style=profile.style,
        timeframe=profile.timeframe,
        direction=direction,
        status=status,
        rsi=rsi_value,
        k=latest_k,
        d=latest_d,
        j=latest_j,
        crossover_recent=crossover_recent,
        reason=reason,
        bars=bars,
    )


def scan_ticker(
    ticker: str,
    datasets: Mapping[TradeStyle, pd.DataFrame],
    profiles: Mapping[TradeStyle, ScanProfile] | None = None,
) -> list[SetupResult]:
    """Evaluate one ticker for both short-term and swing setups.

    Each dataset must contain high, low and close columns.
    Returns four independent results:
    short-term bullish/bearish and swing bullish/bearish.
    """

    if not ticker or not ticker.strip():
        raise ValueError("Ticker cannot be empty.")

    selected_profiles = dict(profiles or DEFAULT_PROFILES)

    expected_styles = {
        TradeStyle.SHORT_TERM,
        TradeStyle.SWING,
    }

    if set(selected_profiles) != expected_styles:
        raise ValueError(
            "Profiles must contain SHORT_TERM and SWING."
        )

    if set(datasets) != expected_styles:
        raise ValueError(
            "Datasets must contain SHORT_TERM and SWING."
        )

    results = []

    for style in (
        TradeStyle.SHORT_TERM,
        TradeStyle.SWING,
    ):
        profile = selected_profiles[style]
        data = datasets[style]

        if not isinstance(data, pd.DataFrame):
             raise TypeError(f"{style.value} data must be a DataFrame.")

        required = {"high", "low", "close"}

        if not required.issubset(data.columns):
            raise ValueError(
                f"{style.value} data requires high, low and close columns."
            )

        close = data["close"]

        rsi_series = calculate_rsi(
            close,
            period=profile.rsi_period,
        )

        kdj = calculate_kdj(
            high=data["high"],
            low=data["low"],
            close=close,
            period=profile.kdj_period,
            k_smoothing=profile.k_smoothing,
            d_smoothing=profile.d_smoothing,
        )

        latest_rsi = rsi_series.iloc[-1] if len(rsi_series) else np.nan

        required_values = [
            latest_rsi,
            kdj["K"].iloc[-1],
            kdj["D"].iloc[-1],
            kdj["J"].iloc[-1],
        ]

        if not all(np.isfinite(value) for value in required_values):
            for direction in Direction:
                results.append(
                    SetupResult(
                        ticker=ticker.upper(),
                        style=style,
                        timeframe=profile.timeframe,
                        direction=direction,
                        status=SetupStatus.INSUFFICIENT_DATA,
                        rsi=None if not np.isfinite(latest_rsi) else float(latest_rsi),
                        k=None,
                        d=None,
                        j=None,
                        crossover_recent=False,
                        reason="Insufficient indicator history for evaluation.",
                        bars=len(data),
                    )
                )
            continue

        for direction in Direction:
            result = _evaluate_direction(
                ticker=ticker.upper(), profile=profile, direction=direction,
                rsi_value=float(latest_rsi), kdj=kdj, bars=len(data),
            )
            results.append(replace(
                result, price_plan=build_underlying_price_plan(data, direction.value)
            ))

    return results
