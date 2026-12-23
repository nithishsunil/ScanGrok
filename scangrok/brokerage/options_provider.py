"""Public.com options-chain adapter and response normalization."""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal, InvalidOperation
from typing import Any

from scangrok.brokerage.options_models import (
    OptionChain,
    OptionContractQuote,
    OptionGreeks,
)
from scangrok.brokerage.public_provider import PublicApiClient, PublicApiError


class PublicOptionsDataError(PublicApiError):
    """Raised when Public returns malformed options market data."""


def _decimal(value: Any, field: str) -> Decimal | None:
    if value is None or value == "":
        return None
    try:
        return Decimal(str(value))
    except (InvalidOperation, ValueError) as exc:
        raise PublicOptionsDataError(f"Invalid numeric value for option field {field}.") from exc


def _integer(value: Any, field: str) -> int | None:
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        raise PublicOptionsDataError(f"Invalid integer value for option field {field}.")
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise PublicOptionsDataError(f"Invalid integer value for option field {field}.") from exc
    if parsed < 0:
        raise PublicOptionsDataError(f"Negative value for option field {field}.")
    return parsed


def _timestamp(value: Any) -> datetime | None:
    if value is None or value == "":
        return None
    if not isinstance(value, str):
        raise PublicOptionsDataError("Invalid option lastTimestamp.")
    try:
        # Keep explicit Z-to-UTC normalization; removing it can change parsing
        # behavior on Python versions that do not accept the Z suffix.
        return datetime.fromisoformat(value.replace("Z", "+00:00"))  # noqa: FURB162
    except ValueError as exc:
        raise PublicOptionsDataError("Invalid option lastTimestamp.") from exc


def _normalize_contract(
    raw: Any,
    *,
    underlying: str,
    expiration_date: str,
    option_type: str,
) -> OptionContractQuote:
    if not isinstance(raw, dict):
        raise PublicOptionsDataError("Public option chain contains a non-object contract.")
    instrument = raw.get("instrument")
    if not isinstance(instrument, dict):
        raise PublicOptionsDataError("Public option contract is missing its instrument.")
    symbol = instrument.get("symbol")
    if not isinstance(symbol, str) or not symbol:
        raise PublicOptionsDataError("Public option contract is missing its OSI symbol.")

    details = raw.get("optionDetails") or {}
    if not isinstance(details, dict):
        raise PublicOptionsDataError("Public optionDetails has an unexpected shape.")
    greeks_data = details.get("greeks") or {}
    if not isinstance(greeks_data, dict):
        raise PublicOptionsDataError("Public option Greeks have an unexpected shape.")

    greeks = OptionGreeks(
        delta=_decimal(greeks_data.get("delta"), "delta"),
        gamma=_decimal(greeks_data.get("gamma"), "gamma"),
        theta=_decimal(greeks_data.get("theta"), "theta"),
        vega=_decimal(greeks_data.get("vega"), "vega"),
        rho=_decimal(greeks_data.get("rho"), "rho"),
        implied_volatility=_decimal(
            greeks_data.get("impliedVolatility"), "impliedVolatility"
        ),
    )
    return OptionContractQuote(
        symbol=symbol,
        underlying=underlying,
        expiration_date=expiration_date,
        option_type=option_type,
        strike=_decimal(details.get("strikePrice"), "strikePrice"),
        bid=_decimal(raw.get("bid"), "bid"),
        ask=_decimal(raw.get("ask"), "ask"),
        last=_decimal(raw.get("last"), "last"),
        mid_price=_decimal(details.get("midPrice"), "midPrice"),
        bid_size=_integer(raw.get("bidSize"), "bidSize"),
        ask_size=_integer(raw.get("askSize"), "askSize"),
        volume=_integer(raw.get("volume"), "volume"),
        open_interest=_integer(raw.get("openInterest"), "openInterest"),
        last_timestamp=_timestamp(raw.get("lastTimestamp")),
        outcome=raw.get("outcome") if isinstance(raw.get("outcome"), str) else None,
        greeks=greeks,
    )


class PublicOptionsMarketDataProvider:
    """Read-only Public.com options expirations and chain provider."""

    provider_name = "public"

    def __init__(self, client: PublicApiClient) -> None:
        self._client = client

    def get_expirations(
        self,
        symbol: str,
        *,
        instrument_type: str = "EQUITY",
    ) -> list[str]:
        return self._client.get_option_expirations(
            symbol, instrument_type=instrument_type
        )

    def get_chain(
        self,
        symbol: str,
        expiration_date: str,
        *,
        instrument_type: str = "EQUITY",
    ) -> OptionChain:
        normalized_symbol = symbol.strip().upper()
        payload = self._client.get_option_chain(
            normalized_symbol,
            expiration_date,
            instrument_type=instrument_type,
        )
        calls = payload.get("calls")
        puts = payload.get("puts")
        if not isinstance(calls, list) or not isinstance(puts, list):
            raise PublicOptionsDataError("Public option chain must include calls and puts.")
        return OptionChain(
            underlying=payload.get("baseSymbol", normalized_symbol),
            expiration_date=expiration_date,
            calls=tuple(
                _normalize_contract(
                    contract,
                    underlying=normalized_symbol,
                    expiration_date=expiration_date,
                    option_type="CALL",
                )
                for contract in calls
            ),
            puts=tuple(
                _normalize_contract(
                    contract,
                    underlying=normalized_symbol,
                    expiration_date=expiration_date,
                    option_type="PUT",
                )
                for contract in puts
            ),
        )
