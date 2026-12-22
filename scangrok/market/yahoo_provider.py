"""Yahoo Finance adapter for equity quotes and historical dollar liquidity."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from math import isfinite
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

from scangrok.scanner.tradeability_engine import QuoteSnapshot

MARKET_TIMEZONE = ZoneInfo("America/New_York")
INTRADAY_PERIOD = "1d"
INTRADAY_INTERVAL = "1m"
DAILY_PERIOD = "3mo"
DAILY_INTERVAL = "1d"
AVERAGE_DOLLAR_VOLUME_DAYS = 20


class MarketDataError(RuntimeError):
    """Raised when a provider cannot produce usable market data."""


@dataclass(frozen=True)
class MarketDataBatch:
    """Quotes and per-symbol errors returned by one provider request."""

    provider: str
    quotes: dict[str, QuoteSnapshot]
    errors: dict[str, str]

    @property
    def tickers_requested(self) -> int:
        return len(self.quotes) + len(self.errors)


def _default_ticker_factory(ticker: str) -> Any:
    """Import yfinance lazily so consumers can inject a test provider."""

    import yfinance as yf

    return yf.Ticker(ticker)


def _as_market_datetime(value: Any) -> datetime:
    """Convert a pandas timestamp without inventing a missing timezone."""

    timestamp = pd.Timestamp(value)
    return timestamp.to_pydatetime()


def _average_daily_dollar_volume(
    history: pd.DataFrame,
    current_date: datetime,
) -> float | None:
    """Average close * volume over the last 20 completed trading sessions."""

    if history.empty or not {"Close", "Volume"}.issubset(history.columns):
        return None

    close = pd.to_numeric(history["Close"], errors="coerce")
    volume = pd.to_numeric(history["Volume"], errors="coerce")
    dollar_volume = close * volume

    index = pd.DatetimeIndex(history.index)
    session_dates = (
        index.tz_convert(MARKET_TIMEZONE).date
        if index.tz is not None
        else index.date
    )
    market_date = current_date.astimezone(MARKET_TIMEZONE).date()
    completed = dollar_volume.loc[
        [session_date < market_date for session_date in session_dates]
    ]
    completed = completed[
        completed.map(lambda value: isfinite(float(value)) and value > 0)
    ].tail(AVERAGE_DOLLAR_VOLUME_DAYS)

    if completed.empty:
        return None

    average = float(completed.mean())
    return average if isfinite(average) and average > 0 else None


class YahooFinanceMarketDataProvider:
    """Fetch one-minute quote bars and 20-session dollar-volume averages.

    The quote timestamp is the timestamp of Yahoo's latest one-minute bar,
    not a guaranteed exchange-level tick timestamp. The tradeability engine
    remains responsible for enforcing the configured freshness limit.
    """

    provider_name = "yahoo_finance"

    def __init__(
        self,
        ticker_factory: Callable[[str], Any] | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self._ticker_factory = ticker_factory or _default_ticker_factory
        self._clock = clock or (lambda: datetime.now(UTC))

    def fetch_quote(self, ticker: str) -> QuoteSnapshot:
        """Fetch a quote and completed-session dollar-volume average."""

        if not isinstance(ticker, str) or not ticker.strip():
            raise ValueError("Ticker must be a non-empty string.")

        symbol = ticker.strip().upper()
        now = self._clock()
        if now.tzinfo is None or now.utcoffset() is None:
            raise ValueError("Provider clock must return a timezone-aware datetime.")

        instrument = self._ticker_factory(symbol)
        intraday = instrument.history(
            period=INTRADAY_PERIOD,
            interval=INTRADAY_INTERVAL,
            auto_adjust=False,
            actions=False,
            prepost=False,
        )
        daily = instrument.history(
            period=DAILY_PERIOD,
            interval=DAILY_INTERVAL,
            auto_adjust=False,
            actions=False,
            prepost=False,
        )

        last_price: float | None = None
        quote_timestamp: datetime | None = None

        if (
            isinstance(intraday, pd.DataFrame)
            and not intraday.empty
            and "Close" in intraday.columns
        ):
            closes = pd.to_numeric(intraday["Close"], errors="coerce").dropna()
            if not closes.empty:
                candidate_price = float(closes.iloc[-1])
                if isfinite(candidate_price) and candidate_price > 0:
                    last_price = candidate_price
                    quote_timestamp = _as_market_datetime(closes.index[-1])

        average_dollar_volume = (
            _average_daily_dollar_volume(daily, now)
            if isinstance(daily, pd.DataFrame)
            else None
        )

        return QuoteSnapshot(
            ticker=symbol,
            last_price=last_price,
            average_daily_dollar_volume=average_dollar_volume,
            timestamp=quote_timestamp,
        )

    def fetch_quotes(self, tickers: Sequence[str]) -> MarketDataBatch:
        """Fetch each ticker independently so one provider error is isolated."""

        if isinstance(tickers, (str, bytes)) or not isinstance(tickers, Sequence):
            raise TypeError("tickers must be a sequence of ticker strings.")

        normalized_tickers: list[str] = []
        seen: set[str] = set()
        for ticker in tickers:
            if not isinstance(ticker, str) or not ticker.strip():
                raise ValueError("Every ticker must be a non-empty string.")

            symbol = ticker.strip().upper()
            if symbol in seen:
                raise ValueError(f"Duplicate ticker after normalization: {symbol}")
            seen.add(symbol)
            normalized_tickers.append(symbol)

        quotes: dict[str, QuoteSnapshot] = {}
        errors: dict[str, str] = {}

        for symbol in normalized_tickers:
            try:
                quotes[symbol] = self.fetch_quote(symbol)
            except (OSError, ValueError, TypeError, KeyError, IndexError, RuntimeError) as exc:
                errors[symbol] = f"{type(exc).__name__}: {exc}"

        return MarketDataBatch(
            provider=self.provider_name,
            quotes=quotes,
            errors=errors,
        )
