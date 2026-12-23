"""Tests for the read-only Public.com brokerage API adapter."""

import httpx
import pytest

from scangrok.brokerage.public_provider import PublicApiClient, PublicApiError


def make_client(handler, account_number="acct-1"):
    transport = httpx.MockTransport(handler)
    http = httpx.Client(transport=transport)
    return PublicApiClient(
        "test-secret",
        account_number,
        http_client=http,
    )


def test_authenticates_and_reads_accounts_portfolio_and_quotes():
    calls = []

    def handler(request):
        calls.append(request)
        if request.url.path.endswith("/access-tokens"):
            assert request.method == "POST"
            assert request.read()
            return httpx.Response(200, json={"accessToken": "test-token"})
        assert request.headers["Authorization"] == "Bearer test-token"
        if request.url.path == "/userapigateway/trading/account":
            return httpx.Response(
                200,
                json={"accounts": [{"accountId": "acct-1", "accountType": "BROKERAGE"}]},
            )
        if request.url.path.endswith("/portfolio/v2"):
            return httpx.Response(
                200,
                json={"accountId": "acct-1", "positions": [{"symbol": "AAPL"}]},
            )
        if request.url.path.endswith("/quotes"):
            assert request.method == "POST"
            assert request.read()
            return httpx.Response(
                200,
                json={"quotes": [{"instrument": {"symbol": "AAPL"}, "last": "200.00"}]},
            )
        return httpx.Response(404)

    client = make_client(handler)
    try:
        accounts = client.get_accounts()
        portfolio = client.get_portfolio()
        quotes = client.get_quotes(["aapl"])

        assert accounts[0]["accountId"] == "acct-1"
        assert portfolio["positions"][0]["symbol"] == "AAPL"
        assert quotes[0]["last"] == "200.00"
        # Authentication + explicit account list + account resolution +
        # portfolio + quotes.
        assert len(calls) == 5
        assert all("test-secret" not in str(call.headers) for call in calls)
    finally:
        client.close()


def test_selects_single_account_when_no_account_number_configured():
    def handler(request):
        if request.url.path.endswith("/access-tokens"):
            return httpx.Response(200, json={"accessToken": "token"})
        if request.url.path.endswith("/trading/account"):
            return httpx.Response(200, json={"accounts": [{"accountId": "only-account"}]})
        if request.url.path.endswith("/portfolio/v2"):
            return httpx.Response(200, json={"accountId": "only-account"})
        return httpx.Response(404)

    client = make_client(handler, account_number=None)
    try:
        assert client.get_portfolio()["accountId"] == "only-account"
    finally:
        client.close()


def test_requires_account_selection_when_multiple_accounts_exist():
    def handler(request):
        if request.url.path.endswith("/access-tokens"):
            return httpx.Response(200, json={"accessToken": "token"})
        return httpx.Response(
            200,
            json={"accounts": [{"accountId": "one"}, {"accountId": "two"}]},
        )

    client = make_client(handler, account_number=None)
    try:
        with pytest.raises(PublicApiError, match="Multiple Public accounts"):
            client.get_portfolio()
    finally:
        client.close()


def test_rejects_unmatched_configured_account():
    def handler(request):
        if request.url.path.endswith("/access-tokens"):
            return httpx.Response(200, json={"accessToken": "token"})
        return httpx.Response(200, json={"accounts": [{"accountId": "other"}]})

    client = make_client(handler)
    try:
        with pytest.raises(PublicApiError, match="did not uniquely match"):
            client.get_portfolio()
    finally:
        client.close()


def test_refreshes_token_once_after_unauthorized_response():
    token_count = 0

    def handler(request):
        nonlocal token_count
        if request.url.path.endswith("/access-tokens"):
            token_count += 1
            return httpx.Response(200, json={"accessToken": f"token-{token_count}"})
        if request.url.path.endswith("/trading/account"):
            if request.headers["Authorization"] == "Bearer token-1":
                return httpx.Response(401)
            return httpx.Response(200, json={"accounts": []})
        return httpx.Response(404)

    client = make_client(handler, account_number=None)
    try:
        assert client.get_accounts() == []
        assert token_count == 2
    finally:
        client.close()


def test_quote_symbols_are_normalized_and_validated():
    def handler(request):
        if request.url.path.endswith("/access-tokens"):
            return httpx.Response(200, json={"accessToken": "token"})
        if request.url.path.endswith("/trading/account"):
            return httpx.Response(200, json={"accounts": [{"accountId": "acct-1"}]})
        if request.url.path.endswith("/quotes"):
            return httpx.Response(200, json={"quotes": []})
        return httpx.Response(404)

    client = make_client(handler)
    try:
        assert client.get_quotes([]) == []
        with pytest.raises(ValueError, match="Duplicate quote symbol"):
            client.get_quotes(["aapl", "AAPL"])
        with pytest.raises(ValueError, match="non-empty"):
            client.get_quotes([""])
    finally:
        client.close()


def test_missing_secret_key_is_rejected():
    with pytest.raises(ValueError, match="secret key"):
        PublicApiClient(" ")
