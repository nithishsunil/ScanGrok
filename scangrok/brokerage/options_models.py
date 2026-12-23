"""Provider-neutral normalized option-chain data models."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal


@dataclass(frozen=True)
class OptionGreeks:
    """Option sensitivities and implied volatility when supplied by a provider."""

    delta: Decimal | None = None
    gamma: Decimal | None = None
    theta: Decimal | None = None
    vega: Decimal | None = None
    rho: Decimal | None = None
    implied_volatility: Decimal | None = None


@dataclass(frozen=True)
class OptionContractQuote:
    """Normalized quote and contract metadata for one listed option."""

    symbol: str
    underlying: str
    expiration_date: str
    option_type: str
    strike: Decimal | None
    bid: Decimal | None
    ask: Decimal | None
    last: Decimal | None
    mid_price: Decimal | None
    bid_size: int | None
    ask_size: int | None
    volume: int | None
    open_interest: int | None
    last_timestamp: datetime | None
    outcome: str | None
    greeks: OptionGreeks


@dataclass(frozen=True)
class OptionChain:
    """Calls and puts returned for one underlying and expiration."""

    underlying: str
    expiration_date: str
    calls: tuple[OptionContractQuote, ...]
    puts: tuple[OptionContractQuote, ...]
    provider: str = "public"
