"""Deterministic pre-scan filters for equity tradeability."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum


@dataclass(frozen=True)
class TradeabilityConfig:
    """Thresholds used to decide whether an equity is actionable."""

    min_share_price: float = 10.0
    min_average_daily_dollar_volume: float = 20_000_000.0
    max_quote_age_seconds: float = 300.0

    def __post_init__(self) -> None:
        values = (
            ("min_share_price", self.min_share_price),
            (
                "min_average_daily_dollar_volume",
                self.min_average_daily_dollar_volume,
            ),
            ("max_quote_age_seconds", self.max_quote_age_seconds),
        )
        for name, value in values:
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value <= 0
            ):
                raise ValueError(f"{name} must be a finite positive number.")


@dataclass(frozen=True)
class QuoteSnapshot:
    """Market quote and liquidity metric supplied by a market-data adapter.

    average_daily_dollar_volume should be calculated from historical daily
    price * volume data by the provider adapter, not inferred from the latest
    trade price multiplied by average share volume.
    """

    ticker: str
    last_price: float | None
    average_daily_dollar_volume: float | None
    timestamp: datetime | None
    price_provider: str | None = None
    liquidity_provider: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.ticker, str) or not self.ticker.strip():
            raise ValueError("Quote ticker must be a non-empty string.")


class TradeabilityStatus(StrEnum):
    TRADEABLE = "TRADEABLE"
    REJECTED = "REJECTED"


@dataclass(frozen=True)
class TradeabilityDecision:
    """Auditable tradeability decision for one ticker."""

    ticker: str
    status: TradeabilityStatus
    last_price: float | None
    average_daily_dollar_volume: float | None
    quote_age_seconds: float | None
    reasons: tuple[str, ...]

    @property
    def is_tradeable(self) -> bool:
        return self.status == TradeabilityStatus.TRADEABLE


@dataclass(frozen=True)
class TradeabilityBatch:
    """Tradeability decisions for one universe snapshot."""

    decisions: tuple[TradeabilityDecision, ...]

    @property
    def tradeable_tickers(self) -> tuple[str, ...]:
        return tuple(
            decision.ticker
            for decision in self.decisions
            if decision.is_tradeable
        )

    @property
    def rejected(self) -> tuple[TradeabilityDecision, ...]:
        return tuple(
            decision
            for decision in self.decisions
            if not decision.is_tradeable
        )


def evaluate_quote(
    ticker: str,
    quote: QuoteSnapshot | None,
    config: TradeabilityConfig | None = None,
    now: datetime | None = None,
) -> TradeabilityDecision:
    """Evaluate one ticker; missing, stale, or invalid quotes are rejected."""

    selected_config = config or TradeabilityConfig()
    if not isinstance(ticker, str):
        raise TypeError("Ticker must be a string.")
    current_time = now or datetime.now(UTC)
    if current_time.tzinfo is None or current_time.utcoffset() is None:
        raise ValueError("now must be timezone-aware.")

    normalized_ticker = ticker.strip().upper()
    if not normalized_ticker:
        raise ValueError("Ticker must be a non-empty string.")

    if quote is None:
        return TradeabilityDecision(
            ticker=normalized_ticker,
            status=TradeabilityStatus.REJECTED,
            last_price=None,
            average_daily_dollar_volume=None,
            quote_age_seconds=None,
            reasons=("quote_missing",),
        )

    reasons: list[str] = []
    quote_age: float | None = None

    if quote.timestamp is None:
        reasons.append("quote_timestamp_missing")
    elif (
        quote.timestamp.tzinfo is None
        or quote.timestamp.utcoffset() is None
    ):
        reasons.append("quote_timestamp_timezone_missing")
    else:
        quote_age = (current_time - quote.timestamp).total_seconds()
        if quote_age < 0:
            reasons.append("quote_timestamp_in_future")
        elif quote_age > selected_config.max_quote_age_seconds:
            reasons.append("quote_stale")

    price = quote.last_price
    if (
        isinstance(price, bool)
        or not isinstance(price, (int, float))
        or not math.isfinite(price)
        or price <= 0
    ):
        reasons.append("price_missing_or_invalid")
        normalized_price = None
    else:
        normalized_price = float(price)
        if normalized_price < selected_config.min_share_price:
            reasons.append("price_below_minimum")

    dollar_volume = quote.average_daily_dollar_volume
    if (
        isinstance(dollar_volume, bool)
        or not isinstance(dollar_volume, (int, float))
        or not math.isfinite(dollar_volume)
        or dollar_volume < 0
    ):
        reasons.append("average_dollar_volume_missing_or_invalid")
        normalized_dollar_volume = None
    else:
        normalized_dollar_volume = float(dollar_volume)
        if (
            normalized_dollar_volume
            < selected_config.min_average_daily_dollar_volume
        ):
            reasons.append("average_dollar_volume_below_minimum")

    return TradeabilityDecision(
        ticker=normalized_ticker,
        status=(
            TradeabilityStatus.REJECTED
            if reasons
            else TradeabilityStatus.TRADEABLE
        ),
        last_price=normalized_price,
        average_daily_dollar_volume=normalized_dollar_volume,
        quote_age_seconds=quote_age,
        reasons=tuple(reasons),
    )


def filter_tradeable_tickers(
    tickers: Sequence[str],
    quotes: Mapping[str, QuoteSnapshot],
    config: TradeabilityConfig | None = None,
    now: datetime | None = None,
) -> TradeabilityBatch:
    """Filter a universe using quote freshness, price, and dollar liquidity.

    The function preserves input ticker order and produces an explicit
    rejection decision for every ticker without a matching quote.
    """

    if isinstance(tickers, (str, bytes)) or not isinstance(tickers, Sequence):
        raise TypeError("tickers must be a sequence of ticker strings.")
    if not isinstance(quotes, Mapping):
        raise TypeError("quotes must be a ticker-to-QuoteSnapshot mapping.")

    normalized_tickers: list[str] = []
    seen: set[str] = set()
    for ticker in tickers:
        if not isinstance(ticker, str) or not ticker.strip():
            raise ValueError("Every ticker must be a non-empty string.")
        normalized = ticker.strip().upper()
        if normalized in seen:
            raise ValueError(
                f"Duplicate ticker after normalization: {normalized}"
            )
        seen.add(normalized)
        normalized_tickers.append(normalized)

    normalized_quotes: dict[str, QuoteSnapshot] = {}
    for ticker, quote in quotes.items():
        if not isinstance(ticker, str) or not ticker.strip():
            raise ValueError("Every quote key must be a non-empty string.")
        normalized = ticker.strip().upper()
        if normalized in normalized_quotes:
            raise ValueError(
                f"Duplicate quote ticker after normalization: {normalized}"
            )
        if not isinstance(quote, QuoteSnapshot):
            raise TypeError(f"Quote for {normalized} must be a QuoteSnapshot.")
        if quote.ticker.strip().upper() != normalized:
            raise ValueError(
                f"Quote ticker {quote.ticker!r} does not match key {ticker!r}."
            )
        normalized_quotes[normalized] = quote

    decisions = tuple(
        evaluate_quote(
            ticker,
            normalized_quotes.get(ticker),
            config=config,
            now=now,
        )
        for ticker in normalized_tickers
    )
    return TradeabilityBatch(decisions=decisions)
