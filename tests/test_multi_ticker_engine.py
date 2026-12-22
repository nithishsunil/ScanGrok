
import numpy as np
import pandas as pd
import pytest

from scangrok.scanner.dual_style_engine import (
    Direction,
    SetupStatus,
    TradeStyle,
)
from scangrok.scanner.multi_ticker_engine import scan_watchlist


def make_ohlc(closes):
    close = np.asarray(closes, dtype=float)

    return pd.DataFrame(
        {
            "high": close + 1.0,
            "low": close - 1.0,
            "close": close,
        }
    )


def make_datasets(short_prices, swing_prices):
    return {
        TradeStyle.SHORT_TERM: make_ohlc(short_prices),
        TradeStyle.SWING: make_ohlc(swing_prices),
    }


def make_watchlist():
    return {
        "AAPL": make_datasets(
            np.linspace(100, 120, 100),
            np.linspace(100, 120, 100),
        ),
        "MSFT": make_datasets(
            np.linspace(150, 100, 100),
            np.linspace(150, 100, 100),
        ),
        "NVDA": make_datasets(
            np.linspace(100, 110, 100),
            np.linspace(100, 110, 100),
        ),
    }


def test_scans_all_tickers():
    batch = scan_watchlist(make_watchlist())

    assert batch.tickers_submitted == 3
    assert batch.tickers_scanned == 3
    assert len(batch.results) == 12
    assert batch.errors == {}


def test_each_ticker_has_four_results():
    batch = scan_watchlist(make_watchlist())

    for ticker in ("AAPL", "MSFT", "NVDA"):
        ticker_results = [
            result for result in batch.results
            if result.ticker == ticker
        ]

        assert len(ticker_results) == 4


def test_both_styles_are_evaluated():
    batch = scan_watchlist(make_watchlist())

    assert {
        result.style for result in batch.results
    } == {
        TradeStyle.SHORT_TERM,
        TradeStyle.SWING,
    }


def test_results_are_ranked_by_status():
    batch = scan_watchlist(make_watchlist())

    priorities = {
        SetupStatus.QUALIFIED: 0,
        SetupStatus.WATCHLIST: 1,
        SetupStatus.NO_SETUP: 2,
        SetupStatus.INSUFFICIENT_DATA: 3,
    }

    actual = [
        priorities[result.status]
        for result in batch.results
    ]

    assert actual == sorted(actual)


def test_qualified_results_are_separated():
    batch = scan_watchlist(make_watchlist())

    assert all(
        result.status == SetupStatus.QUALIFIED
        for result in batch.qualified
    )


def test_invalid_ticker_does_not_stop_other_scans():
    watchlist = make_watchlist()
    watchlist["BAD"] = {
        TradeStyle.SHORT_TERM: pd.DataFrame(
            {"close": [100, 101, 102]}
        ),
        TradeStyle.SWING: make_ohlc(np.linspace(100, 120, 100)),
    }

    batch = scan_watchlist(watchlist)

    assert batch.tickers_submitted == 4
    assert batch.tickers_scanned == 3
    assert "BAD" in batch.errors
    assert any(result.ticker == "AAPL" for result in batch.results)


def test_ticker_names_are_normalized():
    watchlist = {
        " aapl ": make_datasets(
            np.linspace(100, 120, 100),
            np.linspace(100, 120, 100),
        )
    }

    batch = scan_watchlist(watchlist)

    assert all(result.ticker == "AAPL" for result in batch.results)


def test_duplicate_normalized_tickers_rejected():
    watchlist = {
        "AAPL": make_datasets(
            np.linspace(100, 120, 100),
            np.linspace(100, 120, 100),
        ),
        "aapl": make_datasets(
            np.linspace(100, 120, 100),
            np.linspace(100, 120, 100),
        ),
    }

    with pytest.raises(ValueError, match="Duplicate ticker"):
        scan_watchlist(watchlist)


def test_empty_watchlist_returns_empty_batch():
    batch = scan_watchlist({})

    assert batch.results == ()
    assert batch.errors == {}
    assert batch.tickers_submitted == 0
    assert batch.tickers_scanned == 0


def test_invalid_watchlist_rejected():
    with pytest.raises(TypeError, match="Watchlist"):
        scan_watchlist(["AAPL", "MSFT"])


def test_insufficient_history_is_not_an_error():
    short_history = np.linspace(100, 105, 14)

    watchlist = {
        "TEST": make_datasets(short_history, short_history)
    }

    batch = scan_watchlist(watchlist)

    assert batch.tickers_scanned == 1
    assert batch.errors == {}
    assert len(batch.insufficient_data) == 4


def test_bullish_and_bearish_directions_are_preserved():
    batch = scan_watchlist(make_watchlist())

    assert {
        result.direction for result in batch.results
    } == {
        Direction.BULLISH,
        Direction.BEARISH,
    }

