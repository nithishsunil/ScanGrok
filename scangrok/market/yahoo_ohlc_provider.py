"""Yahoo Finance historical OHLC adapter for ScanGrok technical scans."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import pandas as pd

from scangrok.scanner.dual_style_engine import TradeStyle


class YahooOHLCError(RuntimeError):
    """Raised when Yahoo Finance cannot return usable historical candles."""


def _default_history_fetcher(
    ticker: str,
    *,
    period: str,
    interval: str,
) -> pd.DataFrame:
    import yfinance as yf

    return yf.Ticker(ticker).history(
        period=period,
        interval=interval,
        auto_adjust=False,
        actions=False,
        prepost=False,
    )


class YahooOHLCProvider:
    """Fetch separate five-minute and daily OHLCV frames from Yahoo Finance.

    Yahoo's five-minute history is subject to Yahoo's retention limits. The
    provider returns the data supplied by Yahoo and does not synthesize bars.
    """

    provider_name = "yahoo_finance"

    def __init__(
        self,
        history_fetcher: Callable[..., pd.DataFrame] | None = None,
        *,
        intraday_period: str = "60d",
        intraday_interval: str = "5m",
        daily_period: str = "2y",
        daily_interval: str = "1d",
    ) -> None:
        self._history_fetcher = history_fetcher or _default_history_fetcher
        self._intraday_period = intraday_period
        self._intraday_interval = intraday_interval
        self._daily_period = daily_period
        self._daily_interval = daily_interval

    @staticmethod
    def _normalize(frame: Any, ticker: str, interval: str) -> pd.DataFrame:
        if not isinstance(frame, pd.DataFrame) or frame.empty:
            raise YahooOHLCError(
                f"Yahoo returned no {interval} candles for {ticker}."
            )
        normalized = frame.copy()
        normalized.columns = [
            str(column).strip().lower().replace(" ", "_")
            for column in normalized.columns
        ]
        required = {"high", "low", "close"}
        missing = required - set(normalized.columns)
        if missing:
            raise YahooOHLCError(
                f"Yahoo {interval} candles for {ticker} are missing: "
                + ", ".join(sorted(missing))
            )
        normalized = normalized.dropna(subset=["high", "low", "close"])
        if normalized.empty:
            raise YahooOHLCError(
                f"Yahoo returned no complete {interval} candles for {ticker}."
            )
        if not normalized.index.is_monotonic_increasing:
            normalized = normalized.sort_index()
        return normalized

    def fetch_daily(self, ticker: str) -> pd.DataFrame:
        """Fetch normalized daily OHLCV history without requesting intraday bars."""
        if not isinstance(ticker, str) or not ticker.strip():
            raise ValueError("Ticker must be a non-empty string.")
        symbol = ticker.strip().upper()
        raw = self._history_fetcher(
            symbol, period=self._daily_period, interval=self._daily_interval
        )
        return self._normalize(raw, symbol, self._daily_interval)

    def fetch_ticker(self, ticker: str) -> dict[str, pd.DataFrame]:
        if not isinstance(ticker, str) or not ticker.strip():
            raise ValueError("Ticker must be a non-empty string.")
        symbol = ticker.strip().upper()
        intraday_raw = self._history_fetcher(
            symbol,
            period=self._intraday_period,
            interval=self._intraday_interval,
        )
        daily_raw = self._history_fetcher(
            symbol,
            period=self._daily_period,
            interval=self._daily_interval,
        )
        return {
            "short_term": self._normalize(
                intraday_raw, symbol, self._intraday_interval
            ),
            "swing": self._normalize(daily_raw, symbol, self._daily_interval),
        }

    def fetch_watchlist(
        self,
        tickers: Sequence[str],
    ) -> tuple[dict[str, dict[TradeStyle, pd.DataFrame]], dict[str, str]]:
        """Fetch both scan timeframes, isolating errors per ticker."""

        if isinstance(tickers, (str, bytes)):
            raise TypeError("tickers must be a sequence, not a string.")
        watchlist: dict[str, dict[TradeStyle, pd.DataFrame]] = {}
        errors: dict[str, str] = {}
        seen: set[str] = set()
        for ticker in tickers:
            if not isinstance(ticker, str) or not ticker.strip():
                raise ValueError("Every ticker must be a non-empty string.")
            symbol = ticker.strip().upper()
            if symbol in seen:
                raise ValueError(f"Duplicate ticker after normalization: {symbol}")
            seen.add(symbol)
            try:
                frames = self.fetch_ticker(symbol)
                watchlist[symbol] = {
                    TradeStyle.SHORT_TERM: frames["short_term"],
                    TradeStyle.SWING: frames["swing"],
                }
            except Exception as exc:  # noqa: BLE001 - isolate provider failures per symbol
                errors[symbol] = f"{type(exc).__name__}: {exc}"
        return watchlist, errors
