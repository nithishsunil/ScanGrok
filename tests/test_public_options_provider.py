"""Tests for Public options expirations, chains, and normalization."""

from decimal import Decimal

import httpx
import pytest

from scangrok.brokerage.options_provider import (
    PublicOptionsDataError,
    PublicOptionsMarketDataProvider,
    build_public_options_provider,
)
from scangrok.brokerage.public_provider import PublicApiClient, PublicApiError


def make_client(handler):
    return PublicApiClient(
        "test-secret",
        "acct-1",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )


def auth_or_account(request):
    if request.url.path.endswith("/access-tokens"):
        return httpx.Response(200, json={"accessToken": "test-token"})
    if request.url.path.endswith("/trading/account"):
        return httpx.Response(
            200, json={"accounts": [{"accountId": "acct-1"}]}
        )
    return None


def test_get_option_expirations_uses_public_marketdata_endpoint():
    requests = []

    def handler(request):
        requests.append(request)
        response = auth_or_account(request)
        if response:
            return response
        assert request.method == "POST"
        assert request.url.path.endswith("/acct-1/option-expirations")
        assert request.read() == (
            b'{"instrument":{"symbol":"SPX","type":"INDEX"}}'
        )
        return httpx.Response(
            200, json={"baseSymbol": "SPX", "expirations": ["2026-12-23"]}
        )

    client = make_client(handler)
    try:
        provider = PublicOptionsMarketDataProvider(client)
        assert provider.get_expirations("spx", instrument_type="index") == [
            "2026-12-23"
        ]
    finally:
        client.close()


def test_get_option_chain_normalizes_calls_puts_quotes_and_greeks():
    def handler(request):
        response = auth_or_account(request)
        if response:
            return response
        assert request.url.path.endswith("/acct-1/option-chain")
        assert request.read() == (
            b'{"instrument":{"symbol":"AAPL","type":"EQUITY"},'
            b'"expirationDate":"2026-12-25"}'
        )
        contract = {
            "instrument": {"symbol": "AAPL261225C00200000", "type": "OPTION"},
            "outcome": "SUCCESS",
            "last": "3.25",
            "lastTimestamp": "2026-12-22T20:15:00Z",
            "bid": "3.20",
            "bidSize": 12,
            "ask": "3.30",
            "askSize": 15,
            "volume": 1234,
            "openInterest": 9876,
            "optionDetails": {
                "strikePrice": "200",
                "midPrice": "3.25",
                "greeks": {
                    "delta": "0.55",
                    "gamma": "0.03",
                    "theta": "-0.08",
                    "vega": "0.12",
                    "rho": "0.01",
                    "impliedVolatility": "0.32",
                },
            },
        }
        put = {
            **contract,
            "instrument": {"symbol": "AAPL261225P00200000", "type": "OPTION"},
        }
        return httpx.Response(
            200, json={"baseSymbol": "AAPL", "calls": [contract], "puts": [put]}
        )

    client = make_client(handler)
    try:
        chain = PublicOptionsMarketDataProvider(client).get_chain(
            "aapl", "2026-12-25"
        )
        call = chain.calls[0]
        put = chain.puts[0]
        assert chain.underlying == "AAPL"
        assert call.option_type == "CALL"
        assert put.option_type == "PUT"
        assert call.symbol == "AAPL261225C00200000"
        assert call.strike == Decimal(200)
        assert call.bid == Decimal("3.20")
        assert call.ask == Decimal("3.30")
        assert call.volume == 1234
        assert call.open_interest == 9876
        assert call.greeks.delta == Decimal("0.55")
        assert call.greeks.implied_volatility == Decimal("0.32")
        assert call.last_timestamp is not None
        assert call.last_timestamp.utcoffset() is not None
    finally:
        client.close()


def test_missing_optional_market_fields_remain_none():
    def handler(request):
        response = auth_or_account(request)
        if response:
            return response
        contract = {
            "instrument": {"symbol": "MSFT261225C00400000", "type": "OPTION"}
        }
        return httpx.Response(
            200, json={"baseSymbol": "MSFT", "calls": [contract], "puts": []}
        )

    client = make_client(handler)
    try:
        contract = PublicOptionsMarketDataProvider(client).get_chain(
            "MSFT", "2026-12-25"
        ).calls[0]
        assert contract.bid is None
        assert contract.ask is None
        assert contract.volume is None
        assert contract.open_interest is None
        assert contract.greeks.delta is None
    finally:
        client.close()


def test_invalid_chain_numeric_value_is_rejected():
    def handler(request):
        response = auth_or_account(request)
        if response:
            return response
        return httpx.Response(
            200,
            json={
                "baseSymbol": "AAPL",
                "calls": [
                    {
                        "instrument": {"symbol": "AAPL261225C00200000"},
                        "bid": "not-a-price",
                    }
                ],
                "puts": [],
            },
        )

    client = make_client(handler)
    try:
        with pytest.raises(PublicOptionsDataError, match="bid"):
            PublicOptionsMarketDataProvider(client).get_chain(
                "AAPL", "2026-12-25"
            )
    finally:
        client.close()


def test_invalid_instrument_type_and_empty_expiration_are_rejected():
    client = make_client(lambda request: httpx.Response(500))
    try:
        with pytest.raises(ValueError, match="EQUITY or INDEX"):
            client.get_option_expirations("AAPL", instrument_type="CRYPTO")
        with pytest.raises(ValueError, match="expiration_date"):
            client.get_option_chain("AAPL", " ")
    finally:
        client.close()


def test_invalid_expirations_response_is_reported():
    def handler(request):
        response = auth_or_account(request)
        if response:
            return response
        return httpx.Response(200, json={"expirations": "not-a-list"})

    client = make_client(handler)
    try:
        with pytest.raises(PublicApiError, match="expiration dates"):
            client.get_option_expirations("AAPL")
    finally:
        client.close()


def test_options_provider_factory_accepts_shared_public_client():
    client = make_client(lambda request: httpx.Response(500))
    try:
        provider = build_public_options_provider(
            {"credentials": {}}, public_client=client
        )
        assert isinstance(provider, PublicOptionsMarketDataProvider)
        assert provider._client is client
    finally:
        client.close()


def test_options_provider_factory_requires_public_secret():
    with pytest.raises(ValueError, match="PUBLIC_SECRET_KEY"):
        build_public_options_provider({"credentials": {}})


def test_non_finite_option_quote_value_is_rejected():
    def handler(request):
        response = auth_or_account(request)
        if response:
            return response
        return httpx.Response(
            200,
            json={
                "baseSymbol": "AAPL",
                "calls": [
                    {
                        "instrument": {"symbol": "AAPL261225C00200000"},
                        "bid": "NaN",
                    }
                ],
                "puts": [],
            },
        )

    client = make_client(handler)
    try:
        with pytest.raises(PublicOptionsDataError, match="Non-finite"):
            PublicOptionsMarketDataProvider(client).get_chain(
                "AAPL", "2026-12-25"
            )
    finally:
        client.close()


def test_fractional_option_volume_is_rejected():
    def handler(request):
        response = auth_or_account(request)
        if response:
            return response
        return httpx.Response(
            200,
            json={
                "baseSymbol": "AAPL",
                "calls": [
                    {
                        "instrument": {"symbol": "AAPL261225C00200000"},
                        "volume": 1.5,
                    }
                ],
                "puts": [],
            },
        )

    client = make_client(handler)
    try:
        with pytest.raises(PublicOptionsDataError, match="integer"):
            PublicOptionsMarketDataProvider(client).get_chain(
                "AAPL", "2026-12-25"
            )
    finally:
        client.close()
