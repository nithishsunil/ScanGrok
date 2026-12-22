"""Provider-neutral orchestration for equity tradeability screening."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Protocol

from scangrok.market.yahoo_provider import MarketDataBatch
from scangrok.scanner.tradeability_engine import (
    TradeabilityBatch,
    TradeabilityConfig,
    filter_tradeable_tickers,
)


class MarketDataProvider(Protocol):
    """Structural contract required by the screening pipeline."""

    def fetch_quotes(self, tickers: Sequence[str]) -> MarketDataBatch:
        """Return provider quotes and isolated per-ticker errors."""


@dataclass(frozen=True)
class TradeabilityScreeningResult:
    """Combined provider diagnostics and deterministic screening decisions."""

    provider: str
    market_data: MarketDataBatch
    screening: TradeabilityBatch


def screen_tradeable_universe(
    tickers: Sequence[str],
    provider: MarketDataProvider,
    config: TradeabilityConfig | None = None,
    now: datetime | None = None,
) -> TradeabilityScreeningResult:
    """Fetch market data, then apply provider-independent tradeability rules.

    Provider failures remain visible in the market-data errors mapping. A
    ticker with no returned quote receives the engine's quote_missing reason.
    """

    market_data = provider.fetch_quotes(tickers)
    screening = filter_tradeable_tickers(
        tickers=tickers,
        quotes=market_data.quotes,
        config=config,
        now=now,
    )
    return TradeabilityScreeningResult(
        provider=market_data.provider,
        market_data=market_data,
        screening=screening,
    )
