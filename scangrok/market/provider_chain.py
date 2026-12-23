"""Primary/secondary market-data routing with quote validation and enrichment."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime
from math import isfinite
from collections.abc import Callable
from typing import Protocol

from scangrok.market.yahoo_provider import MarketDataBatch
from scangrok.scanner.tradeability_engine import QuoteSnapshot


class QuoteBatchProvider(Protocol):
    """Provider contract used by the market-data chain."""

    def fetch_quotes(self, tickers: Sequence[str]) -> MarketDataBatch:
        """Return normalized quotes and per-symbol errors."""


class FallbackMarketDataProvider:
    """Use Public for real-time prices and Yahoo for liquidity/fallback quotes.

    Yahoo is queried for the full requested universe because Public's real-time
    quote response does not contain the 20-session dollar-volume metric used by
    ScanGrok's deterministic tradeability rules. A fresh Public last trade is
    combined with Yahoo liquidity; otherwise a complete Yahoo quote is used.
    """

    provider_name = "public_primary_yahoo_fallback"

    def __init__(
        self,
        primary: QuoteBatchProvider,
        fallback: QuoteBatchProvider,
        *,
        max_quote_age_seconds: float = 300.0,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        if (
            isinstance(max_quote_age_seconds, bool)
            or not isinstance(max_quote_age_seconds, (int, float))
            or not isfinite(max_quote_age_seconds)
            or max_quote_age_seconds <= 0
        ):
            raise ValueError("max_quote_age_seconds must be a finite positive number.")
        self._primary = primary
        self._fallback = fallback
        self._max_quote_age_seconds = float(max_quote_age_seconds)
        self._clock = clock or (lambda: datetime.now(UTC))

    def close(self) -> None:
        """Close providers that own external resources."""
        for provider in (self._primary, self._fallback):
            close = getattr(provider, "close", None)
            if callable(close):
                close()

    def _now(self) -> datetime:
        now = self._clock()
        if now.tzinfo is None or now.utcoffset() is None:
            raise ValueError("Provider clock must return a timezone-aware datetime.")
        return now

    def _fresh_price(self, quote: QuoteSnapshot | None, now: datetime) -> bool:
        if quote is None:
            return False
        price = quote.last_price
        timestamp = quote.timestamp
        if (
            isinstance(price, bool)
            or not isinstance(price, (int, float))
            or not isfinite(price)
            or price <= 0
            or timestamp is None
            or timestamp.tzinfo is None
            or timestamp.utcoffset() is None
        ):
            return False
        age = (now - timestamp).total_seconds()
        return 0 <= age <= self._max_quote_age_seconds

    @staticmethod
    def _valid_liquidity(quote: QuoteSnapshot | None) -> bool:
        if quote is None:
            return False
        value = quote.average_daily_dollar_volume
        return (
            not isinstance(value, bool)
            and isinstance(value, (int, float))
            and isfinite(value)
            and value > 0
        )

    def fetch_quotes(self, tickers: Sequence[str]) -> MarketDataBatch:
        if isinstance(tickers, (str, bytes)) or not isinstance(tickers, Sequence):
            raise TypeError("tickers must be a sequence of ticker strings.")
        normalized: list[str] = []
        seen: set[str] = set()
        for ticker in tickers:
            if not isinstance(ticker, str) or not ticker.strip():
                raise ValueError("Every ticker must be a non-empty string.")
            symbol = ticker.strip().upper()
            if symbol in seen:
                raise ValueError(f"Duplicate ticker after normalization: {symbol}")
            seen.add(symbol)
            normalized.append(symbol)

        if not normalized:
            return MarketDataBatch(
                provider=self.provider_name, quotes={}, errors={}, fallbacks={}
            )

        now = self._now()
        try:
            primary_batch = self._primary.fetch_quotes(normalized)
        except Exception as exc:  # isolate a provider-wide outage and try fallback
            primary_batch = MarketDataBatch(
                provider="primary",
                quotes={},
                errors={symbol: f"{type(exc).__name__}: {exc}" for symbol in normalized},
            )

        try:
            fallback_batch = self._fallback.fetch_quotes(normalized)
        except Exception as exc:  # fallback outage is reported per unresolved ticker
            fallback_batch = MarketDataBatch(
                provider="fallback",
                quotes={},
                errors={symbol: f"{type(exc).__name__}: {exc}" for symbol in normalized},
            )

        quotes: dict[str, QuoteSnapshot] = {}
        errors: dict[str, str] = {}
        fallbacks: dict[str, str] = {}

        for symbol in normalized:
            primary_quote = primary_batch.quotes.get(symbol)
            fallback_quote = fallback_batch.quotes.get(symbol)
            primary_fresh = self._fresh_price(primary_quote, now)
            fallback_has_liquidity = self._valid_liquidity(fallback_quote)

            if primary_fresh and fallback_has_liquidity:
                quotes[symbol] = QuoteSnapshot(
                    ticker=symbol,
                    last_price=primary_quote.last_price,
                    average_daily_dollar_volume=fallback_quote.average_daily_dollar_volume,
                    timestamp=primary_quote.timestamp,
                    price_provider=primary_quote.price_provider or primary_batch.provider,
                    liquidity_provider=fallback_quote.liquidity_provider
                    or fallback_batch.provider,
                )
                continue

            if fallback_quote is not None:
                fallback_complete = (
                    self._fresh_price(fallback_quote, now)
                    and self._valid_liquidity(fallback_quote)
                )
                if fallback_complete:
                    quotes[symbol] = fallback_quote
                    reason = (
                        "primary_quote_stale_or_incomplete"
                        if primary_quote is not None
                        else "primary_quote_unavailable"
                    )
                    fallbacks[symbol] = reason
                    continue

            # Preserve an available primary quote so the downstream engine can
            # explain stale/missing-liquidity rejection rather than hiding it.
            if primary_quote is not None:
                quotes[symbol] = primary_quote

            primary_error = primary_batch.errors.get(symbol)
            fallback_error = fallback_batch.errors.get(symbol)
            if not primary_fresh:
                errors[symbol] = primary_error or "Primary quote missing, stale, or invalid."
            elif not fallback_has_liquidity:
                errors[symbol] = fallback_error or "Yahoo liquidity data missing or invalid."
            if fallback_quote is not None and primary_quote is not None:
                fallbacks[symbol] = "fallback_data_incomplete"

        return MarketDataBatch(
            provider=self.provider_name,
            quotes=quotes,
            errors=errors,
            fallbacks=fallbacks,
        )
