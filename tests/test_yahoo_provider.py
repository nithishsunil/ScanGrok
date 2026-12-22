"""Tests for the Yahoo Finance equity market-data adapter."""

from datetime import UTC, datetime

import pandas as pd
import pytest

from scangrok.market.yahoo_provider import (
    MarketDataBatch,
    YahooFinanceMarketDataProvider,
    _average_daily_dollar_volume,
)


class FakeTicker:
    def __init__(self, intraday, daily):
        self._intraday = intraday
        self._daily = daily
        self.calls = []

    def history(self, **kwargs):
        self.calls.append(kwargs)
        if kwargs["interval"] == "1m":
            return self._intraday
        return self._daily


def _daily_history(now: datetime) -> pd.DataFrame:
    dates = pd.bdate_range(end=now.date(), periods=22, tz="America/New_York")
    return pd.DataFrame(
        {
            "Close": [100.0] * len(dates),
            "Volume": [250_000] * len(dates),
        },
        index=dates,
    )


def test_average_dollar_volume_uses_last_20_completed_sessions():
    now = datetime(2026, 12, 22, 16, 0, tzinfo=UTC)
    daily = _daily_history(now)

    average = _average_daily_dollar_volume(daily, now)

    assert average == pytest.approx(25_000_000.0)


def test_average_dollar_volume_excludes_current_session():
    now = datetime(2026, 12, 22, 16, 0, tzinfo=UTC)
    daily = pd.DataFrame(
        {
            "Close": [100.0, 100.0, 100.0],
            "Volume": [200_000, 300_000, 9_000_000],
        },
        index=pd.DatetimeIndex(
            [
                "2026-12-18",
                "2026-12-21",
                "2026-12-22",
            ],
            tz="America/New_York",
        ),
    )

    assert _average_daily_dollar_volume(daily, now) == pytest.approx(25_000_000.0)


def test_fetch_quote_returns_latest_bar_and_dollar_volume():
    now = datetime(2026, 12, 22, 16, 0, tzinfo=UTC)
    timestamp = pd.Timestamp("2026-12-22 10:00", tz="America/New_York")
    intraday = pd.DataFrame(
        {"Close": [101.25, 102.50]},
        index=pd.DatetimeIndex(
            [timestamp - pd.Timedelta(minutes=1), timestamp]
        ),
    )
    daily = _daily_history(now)
    instrument = FakeTicker(intraday, daily)
    provider = YahooFinanceMarketDataProvider(
        ticker_factory=lambda symbol: instrument,
        clock=lambda: now,
    )

    quote = provider.fetch_quote("aapl")

    assert quote.ticker == "AAPL"
    assert quote.last_price == pytest.approx(102.50)
    assert quote.timestamp == timestamp.to_pydatetime()
    assert quote.average_daily_dollar_volume == pytest.approx(25_000_000.0)
    assert len(instrument.calls) == 2


def test_fetch_quote_keeps_missing_intraday_data_explicit():
    now = datetime(2026, 12, 22, 16, 0, tzinfo=UTC)
    instrument = FakeTicker(pd.DataFrame(), _daily_history(now))
    provider = YahooFinanceMarketDataProvider(
        ticker_factory=lambda symbol: instrument,
        clock=lambda: now,
    )

    quote = provider.fetch_quote("MSFT")

    assert quote.last_price is None
    assert quote.timestamp is None
    assert quote.average_daily_dollar_volume == pytest.approx(25_000_000.0)


def test_fetch_quotes_isolates_provider_errors():
    now = datetime(2026, 12, 22, 16, 0, tzinfo=UTC)
    good = FakeTicker(
        pd.DataFrame(
            {"Close": [100.0]},
            index=pd.DatetimeIndex(
                ["2026-12-22 10:00"], tz="America/New_York"
            ),
        ),
        _daily_history(now),
    )

    def factory(symbol):
        if symbol == "BAD":
            raise RuntimeError("provider unavailable")
        return good

    provider = YahooFinanceMarketDataProvider(
        ticker_factory=factory,
        clock=lambda: now,
    )

    batch = provider.fetch_quotes(["AAPL", "BAD"])

    assert isinstance(batch, MarketDataBatch)
    assert batch.provider == "yahoo_finance"
    assert set(batch.quotes) == {"AAPL"}
    assert batch.errors == {"BAD": "RuntimeError: provider unavailable"}
    assert batch.tickers_requested == 2


def test_fetch_quotes_rejects_duplicate_normalized_tickers():
    provider = YahooFinanceMarketDataProvider(
        ticker_factory=lambda symbol: None,
        clock=lambda: datetime.now(UTC),
    )

    with pytest.raises(ValueError, match="Duplicate ticker"):
        provider.fetch_quotes(["aapl", "AAPL"])


def test_fetch_quote_rejects_naive_provider_clock():
    provider = YahooFinanceMarketDataProvider(
        ticker_factory=lambda symbol: None,
        clock=lambda: datetime(2026, 12, 22, 10, 0),
    )

    with pytest.raises(ValueError, match="timezone-aware"):
        provider.fetch_quote("AAPL")
