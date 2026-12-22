
"""Coordinate multi-ticker, dual-style technical scans."""

from collections.abc import Mapping
from dataclasses import dataclass

import pandas as pd

from scangrok.scanner.dual_style_engine import (
    Direction,
    SetupResult,
    SetupStatus,
    TradeStyle,
    scan_ticker,
)

STATUS_PRIORITY = {
    SetupStatus.QUALIFIED: 0,
    SetupStatus.WATCHLIST: 1,
    SetupStatus.NO_SETUP: 2,
    SetupStatus.INSUFFICIENT_DATA: 3,
}

STYLE_PRIORITY = {
    TradeStyle.SHORT_TERM: 0,
    TradeStyle.SWING: 1,
}

DIRECTION_PRIORITY = {
    Direction.BULLISH: 0,
    Direction.BEARISH: 1,
}


@dataclass(frozen=True)
class ScanBatch:
    """Combined results from a multi-ticker scan."""

    results: tuple[SetupResult, ...]
    errors: dict[str, str]
    tickers_submitted: int
    tickers_scanned: int

    @property
    def qualified(self) -> tuple[SetupResult, ...]:
        return tuple(
            result for result in self.results
            if result.status == SetupStatus.QUALIFIED
        )

    @property
    def watchlist(self) -> tuple[SetupResult, ...]:
        return tuple(
            result for result in self.results
            if result.status == SetupStatus.WATCHLIST
        )

    @property
    def no_setup(self) -> tuple[SetupResult, ...]:
        return tuple(
            result for result in self.results
            if result.status == SetupStatus.NO_SETUP
        )

    @property
    def insufficient_data(self) -> tuple[SetupResult, ...]:
        return tuple(
            result for result in self.results
            if result.status == SetupStatus.INSUFFICIENT_DATA
        )


def _result_sort_key(result: SetupResult) -> tuple:
    """Sort by qualification, then style, direction and ticker."""

    return (
        STATUS_PRIORITY[result.status],
        STYLE_PRIORITY[result.style],
        DIRECTION_PRIORITY[result.direction],
        result.ticker,
    )


def scan_watchlist(
    watchlist: Mapping[str, Mapping[TradeStyle, pd.DataFrame]],
) -> ScanBatch:
    """Scan all supplied tickers using both trading styles.

    Each ticker maps to its own short-term and swing OHLC datasets.

    A ticker-level ValueError is captured without stopping the
    remaining watchlist. Results are sorted by qualification status.
    """

    if not isinstance(watchlist, Mapping):
        raise TypeError("Watchlist must be a ticker-to-datasets mapping.")

    normalized_watchlist = {}

    for ticker, datasets in watchlist.items():
        if not isinstance(ticker, str) or not ticker.strip():
            raise ValueError("Every watchlist ticker must be a non-empty string.")

        normalized_ticker = ticker.strip().upper()

        if normalized_ticker in normalized_watchlist:
            raise ValueError(
                f"Duplicate ticker after normalization: {normalized_ticker}"
            )

        normalized_watchlist[normalized_ticker] = datasets

    results = []
    errors = {}

    for ticker, datasets in normalized_watchlist.items():
        try:
            ticker_results = scan_ticker(
                ticker=ticker,
                datasets=datasets,
            )
            results.extend(ticker_results)

        except (ValueError, TypeError, KeyError) as exc:
            errors[ticker] = str(exc)

    results.sort(key=_result_sort_key)

    return ScanBatch(
        results=tuple(results),
        errors=errors,
        tickers_submitted=len(normalized_watchlist),
        tickers_scanned=len(normalized_watchlist) - len(errors),
    )

