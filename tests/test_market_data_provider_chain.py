"""Tests for Public-primary/Yahoo-fallback market-data routing."""

from datetime import UTC, datetime, timedelta

from scangrok.market.provider_chain import FallbackMarketDataProvider
from scangrok.market.yahoo_provider import MarketDataBatch
from scangrok.scanner.tradeability_engine import QuoteSnapshot


NOW = datetime(2026, 12, 22, 17, 0, tzinfo=UTC)


class StubProvider:
    def __init__(self, batch=None, error=None):
        self.batch = batch
        self.error = error
        self.requested = None

    def fetch_quotes(self, tickers):
        self.requested = list(tickers)
        if self.error:
            raise self.error
        return self.batch


def quote(
    ticker,
    *,
    price=100.0,
    adv=None,
    timestamp=NOW,
    price_provider=None,
    liquidity_provider=None,
):
    return QuoteSnapshot(
        ticker=ticker,
        last_price=price,
        average_daily_dollar_volume=adv,
        timestamp=timestamp,
        price_provider=price_provider,
        liquidity_provider=liquidity_provider,
    )


def batch(provider, quotes=None, errors=None):
    return MarketDataBatch(
        provider=provider,
        quotes=quotes or {},
        errors=errors or {},
    )


def make_chain(primary, yahoo):
    return FallbackMarketDataProvider(
        primary,
        yahoo,
        max_quote_age_seconds=300,
        clock=lambda: NOW,
    )


def test_fresh_public_price_is_enriched_with_yahoo_liquidity():
    primary = StubProvider(
        batch("public", {"AAPL": quote("AAPL", price=201.0, price_provider="public")})
    )
    yahoo = StubProvider(
        batch(
            "yahoo_finance",
            {
                "AAPL": quote(
                    "AAPL",
                    price=200.0,
                    adv=35_000_000,
                    price_provider="yahoo_finance",
                    liquidity_provider="yahoo_finance",
                )
            },
        )
    )

    result = make_chain(primary, yahoo).fetch_quotes(["AAPL"])
    selected = result.quotes["AAPL"]

    assert selected.last_price == 201.0
    assert selected.average_daily_dollar_volume == 35_000_000
    assert selected.price_provider == "public"
    assert selected.liquidity_provider == "yahoo_finance"
    assert result.errors == {}
    assert result.fallbacks == {}


def test_stale_public_quote_uses_complete_yahoo_quote():
    stale = NOW - timedelta(minutes=10)
    primary = StubProvider(
        batch("public", {"MSFT": quote("MSFT", timestamp=stale, price_provider="public")})
    )
    yahoo = StubProvider(
        batch(
            "yahoo_finance",
            {
                "MSFT": quote(
                    "MSFT",
                    price=420.0,
                    adv=45_000_000,
                    price_provider="yahoo_finance",
                    liquidity_provider="yahoo_finance",
                )
            },
        )
    )

    result = make_chain(primary, yahoo).fetch_quotes(["MSFT"])

    assert result.quotes["MSFT"].last_price == 420.0
    assert result.quotes["MSFT"].price_provider == "yahoo_finance"
    assert result.fallbacks["MSFT"] == "primary_quote_stale_or_incomplete"
    assert result.errors == {}


def test_primary_provider_outage_uses_yahoo_for_requested_tickers():
    primary = StubProvider(error=RuntimeError("Public unavailable"))
    yahoo = StubProvider(
        batch(
            "yahoo_finance",
            {
                "NVDA": quote(
                    "NVDA",
                    price=140.0,
                    adv=60_000_000,
                    price_provider="yahoo_finance",
                    liquidity_provider="yahoo_finance",
                )
            },
        )
    )

    result = make_chain(primary, yahoo).fetch_quotes(["NVDA"])

    assert result.quotes["NVDA"].last_price == 140.0
    assert result.fallbacks["NVDA"] == "primary_quote_unavailable"
    assert result.errors == {}


def test_valid_public_price_without_yahoo_liquidity_is_not_marked_tradeable():
    primary = StubProvider(
        batch("public", {"TSLA": quote("TSLA", price_provider="public")})
    )
    yahoo = StubProvider(
        batch("yahoo_finance", errors={"TSLA": "Yahoo unavailable"})
    )

    result = make_chain(primary, yahoo).fetch_quotes(["TSLA"])

    assert result.quotes["TSLA"].last_price == 100.0
    assert result.quotes["TSLA"].average_daily_dollar_volume is None
    assert result.errors["TSLA"] == "Yahoo unavailable"


def test_yahoo_provider_outage_preserves_public_quote_but_reports_gap():
    primary = StubProvider(
        batch("public", {"AMZN": quote("AMZN", price_provider="public")})
    )
    yahoo = StubProvider(error=RuntimeError("Yahoo unavailable"))

    result = make_chain(primary, yahoo).fetch_quotes(["AMZN"])

    assert result.quotes["AMZN"].price_provider == "public"
    assert result.errors["AMZN"] == "RuntimeError: Yahoo unavailable"


def test_empty_ticker_request_does_not_call_providers():
    primary = StubProvider(batch("public"))
    yahoo = StubProvider(batch("yahoo_finance"))

    result = make_chain(primary, yahoo).fetch_quotes([])

    assert primary.requested is None
    assert yahoo.requested is None
    assert result.quotes == {}
    assert result.errors == {}
