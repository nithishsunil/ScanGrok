"""Tests for normalizing Public.com equity quotes."""

from datetime import UTC, datetime

from scangrok.market.public_provider import PublicMarketDataProvider


class StubPublicClient:
    def __init__(self, quotes=None, error=None):
        self.quotes = quotes or []
        self.error = error
        self.requested = None

    def get_quotes(self, symbols):
        self.requested = list(symbols)
        if self.error:
            raise self.error
        return self.quotes


def test_public_quotes_are_normalized_with_provider_provenance():
    client = StubPublicClient(
        [
            {
                "instrument": {"symbol": "AAPL", "type": "EQUITY"},
                "outcome": "SUCCESS",
                "last": "201.25",
                "lastTimestamp": "2026-12-22T17:00:00Z",
            }
        ]
    )
    batch = PublicMarketDataProvider(client).fetch_quotes(["aapl"])

    quote = batch.quotes["AAPL"]
    assert client.requested == ["AAPL"]
    assert quote.last_price == 201.25
    assert quote.timestamp == datetime(2026, 12, 22, 17, 0, tzinfo=UTC)
    assert quote.average_daily_dollar_volume is None
    assert quote.price_provider == "public"
    assert quote.liquidity_provider is None
    assert batch.errors == {}


def test_public_missing_quote_and_bad_outcome_are_reported():
    client = StubPublicClient(
        [
            {
                "instrument": {"symbol": "MSFT", "type": "EQUITY"},
                "outcome": "NOT_FOUND",
            }
        ]
    )
    batch = PublicMarketDataProvider(client).fetch_quotes(["AAPL", "MSFT"])

    assert "AAPL" in batch.errors
    assert batch.errors["MSFT"] == "Public quote outcome: NOT_FOUND"
    assert "MSFT" not in batch.quotes


def test_public_invalid_price_and_timestamp_remain_explicit():
    client = StubPublicClient(
        [
            {
                "instrument": {"symbol": "NVDA", "type": "EQUITY"},
                "outcome": "SUCCESS",
                "last": "NaN",
                "lastTimestamp": "not-a-timestamp",
            }
        ]
    )
    batch = PublicMarketDataProvider(client).fetch_quotes(["NVDA"])

    quote = batch.quotes["NVDA"]
    assert quote.last_price is None
    assert quote.timestamp is None
