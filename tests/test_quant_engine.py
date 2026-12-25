from datetime import UTC, datetime

import numpy as np
import pandas as pd

from scangrok.scanner.dual_style_engine import (
    Direction,
    SetupResult,
    SetupStatus,
    TradeStyle,
)
from scangrok.scanner.quant_engine import (
    calculate_factors,
    score_scan_setups,
)


def _daily_frame(periods=100, *, offset=0.0, volume=2_000_000.0):
    index = pd.date_range("2026-01-01", periods=periods, freq="B")
    close = pd.Series(np.linspace(100 + offset, 130 + offset, periods), index=index)
    return pd.DataFrame(
        {"high": close + 1.0, "low": close - 1.0, "close": close, "volume": volume},
        index=index,
    )


def _intraday_frame(days=15, *, offset=0.0, volume=10_000.0):
    sessions = pd.date_range("2026-12-01", periods=days, freq="B")
    stamps = [
        session + pd.Timedelta(hours=9, minutes=30 + slot * 5)
        for session in sessions
        for slot in range(6)
    ]
    index = pd.DatetimeIndex(stamps).tz_localize("America/New_York")
    close = pd.Series(np.linspace(100 + offset, 110 + offset, len(index)), index=index)
    return pd.DataFrame(
        {"high": close + 0.5, "low": close - 0.5, "close": close, "volume": volume},
        index=index,
    )


def _setup(style=TradeStyle.SWING, direction=Direction.BULLISH):
    return SetupResult(
        ticker="AAPL",
        style=style,
        timeframe="1d" if style == TradeStyle.SWING else "5m",
        direction=direction,
        status=SetupStatus.QUALIFIED,
        rsi=40.0,
        k=20.0,
        d=15.0,
        j=30.0,
        crossover_recent=True,
        reason="test setup",
        bars=100,
    )


def test_calculate_factors_produces_all_five_factors_for_swing():
    now = datetime(2026, 12, 25, 17, tzinfo=UTC)
    stock = _daily_frame()
    benchmark = _daily_frame(offset=-5.0, volume=1_000_000.0)
    factors = calculate_factors(
        _setup(),
        {TradeStyle.SWING: stock},
        {TradeStyle.SWING: benchmark},
        now=now,
    )
    assert set(factors) == {
        "relative_strength", "setup_quality", "trend_strength",
        "relative_volume", "liquidity",
    }
    assert all(value is not None for value in factors.values())
    assert all(0 <= value <= 100 for value in factors.values())


def test_bearish_relative_strength_is_direction_adjusted():
    now = datetime(2026, 12, 25, 17, tzinfo=UTC)
    stock = _daily_frame()
    benchmark = _daily_frame(offset=-5.0)
    frames = {TradeStyle.SWING: stock}
    benchmark_frames = {TradeStyle.SWING: benchmark}
    bullish = calculate_factors(_setup(direction=Direction.BULLISH), frames, benchmark_frames, now=now)
    bearish = calculate_factors(_setup(direction=Direction.BEARISH), frames, benchmark_frames, now=now)
    assert bullish["relative_strength"] > bearish["relative_strength"]


def test_missing_volume_keeps_quant_score_incomplete():
    now = datetime(2026, 12, 25, 17, tzinfo=UTC)
    stock = _daily_frame().drop(columns=["volume"])
    benchmark = _daily_frame()
    factors = calculate_factors(
        _setup(), {TradeStyle.SWING: stock}, {TradeStyle.SWING: benchmark}, now=now
    )
    assert factors["relative_volume"] is None
    assert factors["liquidity"] is None


def test_missing_benchmark_leaves_relative_strength_incomplete():
    factors = calculate_factors(
        _setup(),
        {TradeStyle.SWING: _daily_frame()},
        None,
        now=datetime(2026, 12, 25, 17, tzinfo=UTC),
    )
    assert factors["relative_strength"] is None


def test_short_term_relative_volume_uses_same_time_slot():
    now = datetime(2026, 12, 25, 17, tzinfo=UTC)
    intraday = _intraday_frame()
    factors = calculate_factors(
        _setup(TradeStyle.SHORT_TERM),
        {
            TradeStyle.SHORT_TERM: intraday,
            TradeStyle.SWING: _daily_frame(),
        },
        {
            TradeStyle.SHORT_TERM: _intraday_frame(offset=-2),
            TradeStyle.SWING: _daily_frame(offset=-2),
        },
        now=now,
    )
    assert factors["relative_volume"] is not None


def test_scoring_enrichment_is_keyed_without_changing_setup():
    setup = _setup()
    scores = score_scan_setups(
        [setup],
        {"AAPL": {TradeStyle.SWING: _daily_frame()}},
        {TradeStyle.SWING: _daily_frame()},
        now=datetime(2026, 12, 25, 17, tzinfo=UTC),
    )
    assert "AAPL_SWING_BULLISH" in scores
    assert scores["AAPL_SWING_BULLISH"].complete
    assert setup.status == SetupStatus.QUALIFIED
