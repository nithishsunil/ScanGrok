"""Yahoo Finance adapter for batched equity quotes and historical dollar liquidity."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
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
DEFAULT_BATCH_SIZE = 100


class MarketDataError(RuntimeError):
    """Raised when a provider cannot produce usable market data."""


@dataclass(frozen=True)
class MarketDataBatch:
    """Quotes and per-symbol errors returned by one provider request."""

    provider: str
    quotes: dict[str, QuoteSnapshot]
    errors: dict[str, str]
    fallbacks: dict[str, str] = field(default_factory=dict)

    @property
    def tickers_requested(self) -> int:
        return len(self.quotes) + len(self.errors)


def _default_ticker_factory(ticker: str) -> Any:
    """Import yfinance lazily so consumers can inject a test provider."""

    import yfinance as yf

    return yf.Ticker(ticker)


def _default_download(tickers: Sequence[str], **kwargs: Any) -> pd.DataFrame:
    """Import yfinance lazily and download a group of symbols in one request."""

    import yfinance as yf

    return yf.download(tickers=list(tickers), **kwargs)


def _as_market_datetime(value: Any) -> datetime:
    """Convert a pandas timestamp without inventing a missing timezone."""

    return pd.Timestamp(value).to_pydatetime()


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


def _ticker_history(
    downloaded: pd.DataFrame,
    ticker: str,
    requested_count: int,
) -> pd.DataFrame:
    """Extract one ticker's OHLCV frame across yfinance column layouts."""

    if not isinstance(downloaded, pd.DataFrame) or downloaded.empty:
        return pd.DataFrame()

    if not isinstance(downloaded.columns, pd.MultiIndex):
        return downloaded if requested_count == 1 else pd.DataFrame()

    for level in range(downloaded.columns.nlevels):
        values = downloaded.columns.get_level_values(level)
        if ticker in values:
            selected = downloaded.xs(ticker, axis=1, level=level, drop_level=True)
            if isinstance(selected, pd.Series):
                return selected.to_frame()
            if isinstance(selected.columns, pd.MultiIndex):
                selected.columns = selected.columns.get_level_values(-1)
            return selected

    return pd.DataFrame()


def _quote_from_history(
    ticker: str,
    intraday: pd.DataFrame,
    daily: pd.DataFrame,
    now: datetime,
) -> QuoteSnapshot:
    last_price: float | None = None
    quote_timestamp: datetime | None = None

    if not intraday.empty and "Close" in intraday.columns:
        closes = pd.to_numeric(intraday["Close"], errors="coerce").dropna()
        if not closes.empty:
            candidate_price = float(closes.iloc[-1])
            if isfinite(candidate_price) and candidate_price > 0:
                last_price = candidate_price
                quote_timestamp = _as_market_datetime(closes.index[-1])

    return QuoteSnapshot(
        ticker=ticker,
        last_price=last_price,
        average_daily_dollar_volume=_average_daily_dollar_volume(daily, now),
        timestamp=quote_timestamp,
        price_provider="yahoo_finance",
        liquidity_provider="yahoo_finance",
    )


class YahooFinanceMarketDataProvider:
    """Fetch batched one-minute bars and 20-session dollar-volume averages.

    Yahoo's timestamp is the latest one-minute bar timestamp, not a guaranteed
    exchange-level tick timestamp. The tradeability engine enforces freshness.
    """

    provider_name = "yahoo_finance"

    def __init__(
        self,
        ticker_factory: Callable[[str], Any] | None = None,
        clock: Callable[[], datetime] | None = None,
        download: Callable[..., pd.DataFrame] | None = None,
        batch_size: int = DEFAULT_BATCH_SIZE,
    ) -> None:
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer.")
        self._ticker_factory = ticker_factory or _default_ticker_factory
        self._clock = clock or (lambda: datetime.now(UTC))
        self._download = download or _default_download
        self._batch_size = batch_size

    def _now(self) -> datetime:
        now = self._clock()
        if now.tzinfo is None or now.utcoffset() is None:
            raise ValueError("Provider clock must return a timezone-aware datetime.")
        return now

    def fetch_quote(self, ticker: str) -> QuoteSnapshot:
        """Fetch one ticker, retained for compatibility and chunk fallback."""

        if not isinstance(ticker, str) or not ticker.strip():
            raise ValueError("Ticker must be a non-empty string.")
        symbol = ticker.strip().upper()
        now = self._now()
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
        return _quote_from_history(
            symbol,
            intraday if isinstance(intraday, pd.DataFrame) else pd.DataFrame(),
            daily if isinstance(daily, pd.DataFrame) else pd.DataFrame(),
            now,
        )

    def fetch_quotes(self, tickers: Sequence[str]) -> MarketDataBatch:
        """Download symbols in bounded chunks, isolating failed chunks by ticker."""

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

        now = self._now()
        quotes: dict[str, QuoteSnapshot] = {}
        errors: dict[str, str] = {}

        for start in range(0, len(normalized_tickers), self._batch_size):
            chunk = normalized_tickers[start : start + self._batch_size]
            try:
                intraday = self._download(
                    chunk,
                    period=INTRADAY_PERIOD,
                    interval=INTRADAY_INTERVAL,
                    auto_adjust=False,
                    actions=False,
                    prepost=False,
                    group_by="ticker",
                    progress=False,
                    threads=True,
                )
                daily = self._download(
                    chunk,
                    period=DAILY_PERIOD,
                    interval=DAILY_INTERVAL,
                    auto_adjust=False,
                    actions=False,
                    prepost=False,
                    group_by="ticker",
                    progress=False,
                    threads=True,
                )
                for symbol in chunk:
                    quotes[symbol] = _quote_from_history(
                        symbol,
                        _ticker_history(intraday, symbol, len(chunk)),
                        _ticker_history(daily, symbol, len(chunk)),
                        now,
                    )
            except (OSError, ValueError, TypeError, KeyError, IndexError, RuntimeError):
                # Retry independently so a single bad symbol does not discard
                # all otherwise usable data from the failed batch.
                for symbol in chunk:
                    try:
                        quotes[symbol] = self.fetch_quote(symbol)
                    except (OSError, ValueError, TypeError, KeyError, IndexError, RuntimeError) as ticker_exc:
                        errors[symbol] = f"{type(ticker_exc).__name__}: {ticker_exc}"

        return MarketDataBatch(
            provider=self.provider_name,
            quotes=quotes,
            errors=errors,
        )
