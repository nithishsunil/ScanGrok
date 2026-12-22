"""Tests for provider-neutral tradeability orchestration."""

from datetime import UTC, datetime

from scangrok.market.tradeability_pipeline import screen_tradeable_universe
from scangrok.market.yahoo_provider import MarketDataBatch
from scangrok.scanner.tradeability_engine import (
    QuoteSnapshot,
    TradeabilityConfig,
    TradeabilityStatus,
)


class StubProvider:
    def fetch_quotes(self, tickers):
        return MarketDataBatch(
            provider="stub",
            quotes={
                "AAPL": QuoteSnapshot(
                    ticker="AAPL",
                    last_price=150.0,
                    average_daily_dollar_volume=50_000_000.0,
                    timestamp=datetime(2026, 12, 22, 17, 0, tzinfo=UTC),
                ),
                "LOW": QuoteSnapshot(
                    ticker="LOW",
                    last_price=5.0,
                    average_daily_dollar_volume=50_000_000.0,
                    timestamp=datetime(2026, 12, 22, 17, 0, tzinfo=UTC),
                ),
            },
            errors={"FAIL": "RuntimeError: test provider failure"},
        )


def test_pipeline_applies_tradeability_rules_and_preserves_errors():
    now = datetime(2026, 12, 22, 17, 1, tzinfo=UTC)
    result = screen_tradeable_universe(
        ["AAPL", "LOW", "FAIL"],
        StubProvider(),
        config=TradeabilityConfig(),
        now=now,
    )

    assert result.provider == "stub"
    assert result.screening.tradeable_tickers == ("AAPL",)
    assert result.screening.decisions[1].reasons == ("price_below_minimum",)
    assert result.screening.decisions[2].status == TradeabilityStatus.REJECTED
    assert result.screening.decisions[2].reasons == ("quote_missing",)
    assert result.market_data.errors["FAIL"].startswith("RuntimeError")
