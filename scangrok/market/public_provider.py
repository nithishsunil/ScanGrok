"""Public.com quote adapter for ScanGrok's normalized market-data contract."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from math import isfinite
from typing import Any

from scangrok.brokerage.public_provider import PublicApiClient, PublicApiError
from scangrok.market.data_models import MarketDataBatch
from scangrok.scanner.tradeability_engine import QuoteSnapshot


def _parse_timestamp(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        # Normalize the UTC suffix for Python versions/parsers that need an offset.
        parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))  # noqa: FURB162
    except ValueError:
        return None
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        return None
    return parsed


def _parse_price(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        price = float(value)
    except (TypeError, ValueError):
        return None
    return price if isfinite(price) and price > 0 else None


class PublicMarketDataProvider:
    """Normalize Public real-time equity quotes into QuoteSnapshot objects.

    Public's quote endpoint supplies last price and last-trade timestamp, but
    not the 20-session average daily dollar volume required by ScanGrok.
    Liquidity enrichment is therefore supplied by Yahoo in the provider chain.
    """

    provider_name = "public"

    def __init__(self, client: PublicApiClient) -> None:
        self._client = client

    def close(self) -> None:
        """Close the underlying Public API client when it owns resources."""
        self._client.close()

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
            return MarketDataBatch(provider=self.provider_name, quotes={}, errors={})

        try:
            payloads = self._client.get_quotes(normalized)
        except (PublicApiError, OSError, RuntimeError) as exc:
            message = f"{type(exc).__name__}: {exc}"
            return MarketDataBatch(
                provider=self.provider_name,
                quotes={},
                errors={symbol: message for symbol in normalized},
            )

        quotes: dict[str, QuoteSnapshot] = {}
        errors: dict[str, str] = {}
        seen_responses: set[str] = set()

        for payload in payloads:
            instrument = payload.get("instrument")
            symbol_value = instrument.get("symbol") if isinstance(instrument, dict) else None
            if not isinstance(symbol_value, str):
                continue
            symbol = symbol_value.strip().upper()
            if symbol not in seen:
                continue
            seen_responses.add(symbol)

            if payload.get("outcome", "SUCCESS") != "SUCCESS":
                errors[symbol] = f"Public quote outcome: {payload.get('outcome')}"
                continue

            quotes[symbol] = QuoteSnapshot(
                ticker=symbol,
                last_price=_parse_price(payload.get("last")),
                average_daily_dollar_volume=None,
                timestamp=_parse_timestamp(payload.get("lastTimestamp")),
                price_provider=self.provider_name,
                liquidity_provider=None,
            )

        for symbol in normalized:
            if symbol not in seen_responses:
                errors.setdefault(symbol, "Public quote missing from response.")

        return MarketDataBatch(
            provider=self.provider_name,
            quotes=quotes,
            errors=errors,
        )
