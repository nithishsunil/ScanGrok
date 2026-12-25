"""Build deterministic, direction-aware Quant factors from Yahoo OHLCV."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, datetime
from math import isfinite, log
from zoneinfo import ZoneInfo

import pandas as pd

from scangrok.scanner.dual_style_engine import Direction, SetupResult, TradeStyle
from scangrok.scanner.scoring import ScoreResult, score_candidate

MARKET_TZ = ZoneInfo("America/New_York")


def _clamp(value: float) -> float:
    return max(0.0, min(100.0, value))


def _valid_series(frame: pd.DataFrame, column: str) -> pd.Series | None:
    if column not in frame.columns:
        return None
    values = pd.to_numeric(frame[column], errors="coerce")
    if values.empty or values.isna().any():
        return None
    if not values.map(lambda value: isfinite(float(value))).all():
        return None
    return values.astype(float)


def _completed_frame(
    frame: pd.DataFrame,
    style: TradeStyle,
    now: datetime,
) -> pd.DataFrame:
    """Exclude the current daily session or an unfinished 5-minute candle."""
    if frame.empty:
        return frame.copy()
    result = frame.sort_index().copy()
    index = pd.DatetimeIndex(result.index)
    market_now = now.astimezone(MARKET_TZ)
    if style == TradeStyle.SWING:
        dates = (
            index.tz_convert(MARKET_TZ).date if index.tz is not None else index.date
        )
        return result.loc[[session_date < market_now.date() for session_date in dates]]
    if index.tz is None:
        # Naive intraday timestamps have no reliable exchange timezone.
        return result.iloc[0:0]
    local_index = index.tz_convert(MARKET_TZ)
    cutoff = market_now.replace(tzinfo=None)
    local_naive = local_index.tz_localize(None)
    return result.loc[local_naive + pd.Timedelta(minutes=5) <= cutoff]


def _return_pct(values: pd.Series, lookback: int) -> float | None:
    if len(values) <= lookback:
        return None
    start = float(values.iloc[-1 - lookback])
    end = float(values.iloc[-1])
    if start <= 0 or not isfinite(start) or not isfinite(end):
        return None
    return (end / start - 1.0) * 100.0


def _relative_strength(
    stock: pd.DataFrame,
    benchmark: pd.DataFrame,
    style: TradeStyle,
    direction: Direction,
) -> float | None:
    stock_close = _valid_series(stock, "close")
    benchmark_close = _valid_series(benchmark, "close")
    lookback = 12 if style == TradeStyle.SHORT_TERM else 20
    if stock_close is None or benchmark_close is None:
        return None
    aligned = pd.concat(
        {"stock": stock_close, "benchmark": benchmark_close},
        axis=1,
        join="inner",
    ).dropna()
    stock_return = _return_pct(aligned["stock"], lookback)
    benchmark_return = _return_pct(aligned["benchmark"], lookback)
    if stock_return is None or benchmark_return is None:
        return None
    directional_excess = stock_return - benchmark_return
    if direction == Direction.BEARISH:
        directional_excess *= -1
    return _clamp(50.0 + directional_excess * 10.0)


def _setup_quality(
    frame: pd.DataFrame,
    direction: Direction,
) -> float | None:
    high = _valid_series(frame, "high")
    low = _valid_series(frame, "low")
    close = _valid_series(frame, "close")
    if high is None or low is None or close is None or len(close) < 11:
        return None
    latest_high, latest_low, latest_close = (
        float(high.iloc[-1]),
        float(low.iloc[-1]),
        float(close.iloc[-1]),
    )
    candle_range = latest_high - latest_low
    if candle_range <= 0:
        return None
    close_location = (latest_close - latest_low) / candle_range
    if direction == Direction.BEARISH:
        close_location = 1.0 - close_location
    moves = close.diff().dropna().tail(10)
    path = float(moves.abs().sum())
    if path <= 0:
        return None
    directional_move = float(close.iloc[-1] - close.iloc[-11])
    if direction == Direction.BEARISH:
        directional_move *= -1
    efficiency = max(-1.0, min(1.0, directional_move / path))
    efficiency_score = (efficiency + 1.0) * 50.0
    return _clamp(close_location * 60.0 + efficiency_score * 0.40)


def _trend_strength(
    frame: pd.DataFrame,
    direction: Direction,
) -> float | None:
    close = _valid_series(frame, "close")
    if close is None or len(close) < 55:
        return None
    ema_fast = close.ewm(span=20, adjust=False).mean()
    ema_slow = close.ewm(span=50, adjust=False).mean()
    separation_pct = (float(ema_fast.iloc[-1]) / float(ema_slow.iloc[-1]) - 1.0) * 100.0
    slope_pct = (float(ema_fast.iloc[-1]) / float(ema_fast.iloc[-6]) - 1.0) * 100.0
    sign = 1.0 if direction == Direction.BULLISH else -1.0
    separation_score = _clamp(50.0 + sign * separation_pct * 100.0)
    slope_score = _clamp(50.0 + sign * slope_pct * 200.0)
    return separation_score * 0.60 + slope_score * 0.40


def _relative_volume(frame: pd.DataFrame, style: TradeStyle) -> float | None:
    volume = _valid_series(frame, "volume")
    if volume is None or len(volume) < 6:
        return None
    if style == TradeStyle.SWING:
        baseline = volume.iloc[-21:-1]
        current = float(volume.iloc[-1])
    else:
        index = pd.DatetimeIndex(frame.index)
        if index.tz is None:
            return None
        local_index = index.tz_convert(MARKET_TZ)
        current_slot = local_index[-1].strftime("%H:%M")
        prior = pd.DataFrame(
            {
                "volume": volume.iloc[:-1].to_numpy(),
                "date": local_index[:-1].date,
                "slot": local_index[:-1].strftime("%H:%M"),
            }
        )
        same_slot = prior.loc[prior["slot"] == current_slot]
        baseline = same_slot.groupby("date", sort=True)["volume"].last().tail(20)
        current = float(volume.iloc[-1])
    if len(baseline) < 5:
        return None
    average = float(baseline.mean())
    if average <= 0 or current < 0:
        return None
    ratio = current / average
    return _clamp(50.0 + (ratio - 1.0) * 50.0)


def _liquidity(daily_frame: pd.DataFrame) -> float | None:
    close = _valid_series(daily_frame, "close")
    volume = _valid_series(daily_frame, "volume")
    if close is None or volume is None or len(close) != len(volume):
        return None
    dollar_volume = (close * volume).tail(20)
    if len(dollar_volume) < 20 or (dollar_volume <= 0).any():
        return None
    average = float(dollar_volume.mean())
    if not isfinite(average) or average <= 0:
        return None
    # $4m -> 0, $20m -> 50, $100m -> 100.
    return _clamp(50.0 + 50.0 * log(average / 20_000_000.0) / log(5.0))


def calculate_factors(
    setup: SetupResult,
    stock_frames: Mapping[TradeStyle, pd.DataFrame],
    benchmark_frames: Mapping[TradeStyle, pd.DataFrame] | None,
    *,
    now: datetime | None = None,
) -> dict[str, float | None]:
    """Calculate the five normalized factors for one ticker/style/direction."""
    current_time = now or datetime.now(UTC)
    if current_time.tzinfo is None or current_time.utcoffset() is None:
        raise ValueError("now must be timezone-aware.")
    style = setup.style
    stock = _completed_frame(
        stock_frames.get(style, pd.DataFrame()), style, current_time
    )
    benchmark = _completed_frame(
        (benchmark_frames or {}).get(style, pd.DataFrame()), style, current_time
    )
    daily = _completed_frame(
        stock_frames.get(TradeStyle.SWING, pd.DataFrame()),
        TradeStyle.SWING,
        current_time,
    )
    return {
        "relative_strength": _relative_strength(
            stock, benchmark, style, setup.direction
        ),
        "setup_quality": _setup_quality(stock, setup.direction),
        "trend_strength": _trend_strength(stock, setup.direction),
        "relative_volume": _relative_volume(stock, style),
        "liquidity": _liquidity(daily),
    }


def score_scan_setups(
    setups: tuple[SetupResult, ...] | list[SetupResult],
    stock_watchlist: Mapping[str, Mapping[TradeStyle, pd.DataFrame]],
    benchmark_frames: Mapping[TradeStyle, pd.DataFrame] | None,
    *,
    now: datetime | None = None,
) -> dict[str, ScoreResult]:
    """Score every technical setup without modifying its technical status."""
    scores: dict[str, ScoreResult] = {}
    for setup in setups:
        frames = stock_watchlist.get(setup.ticker, {})
        factors = calculate_factors(setup, frames, benchmark_frames, now=now)
        key = f"{setup.ticker}_{setup.style.value}_{setup.direction.value}"
        scores[key] = score_candidate(factors)
    return scores
