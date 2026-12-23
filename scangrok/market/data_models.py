"""Shared market-data result models used by all provider adapters."""

from __future__ import annotations

from dataclasses import dataclass, field

from scangrok.scanner.tradeability_engine import QuoteSnapshot


@dataclass(frozen=True)
class MarketDataBatch:
    """Normalized quotes, per-symbol errors, and fallback diagnostics."""

    provider: str
    quotes: dict[str, QuoteSnapshot]
    errors: dict[str, str]
    fallbacks: dict[str, str] = field(default_factory=dict)

    @property
    def tickers_requested(self) -> int:
        """Count distinct requested symbols represented by data or errors."""
        return len(set(self.quotes) | set(self.errors))
