"""Tests for the read-only TradeStation SIM integration."""
from __future__ import annotations

from typing import Any

import pytest
import requests

from scangrok.brokerage.tradestation_sim import (
    SIM_API_BASE_URL,
    TOKEN_URL,
    TradeStationAPIError,
    TradeStationConfigurationError,
    TradeStationSimClient,
    TradeStationSimCredentials,
)


class FakeResponse:
    def __init__(self, payload: Any, status_code: int = 200) -> None:
        self.payload = payload
        self.status_code = status_code

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")

    def json(self) -> Any:
        return self.payload


class FakeSession:
    def __init__(self, *, get_responses: list[FakeResponse] | None = None) -> None:
        self.get_responses = list(get_responses or [])
        self.posts: list[dict[str, Any]] = []
        self.gets: list[dict[str, Any]] = []

    def post(self, url: str, **kwargs: Any) -> FakeResponse:
        self.posts.append({"url": url, **kwargs})
        return FakeResponse({"access_token": "sim-access-token"})

    def get(self, url: str, **kwargs: Any) -> FakeResponse:
        self.gets.append({"url": url, **kwargs})
        return self.get_responses.pop(0)


def credentials() -> TradeStationSimCredentials:
    return TradeStationSimCredentials("client", "secret", "refresh", "SIM123")


def test_requires_all_sim_secrets_and_does_not_require_live_account() -> None:
    env = {
        "TS_CLIENT_ID": "client",
        "TS_CLIENT_SECRET": "secret",
        "TS_REFRESH_TOKEN": "refresh",
        "TS_SIM_ACCOUNT_ID": "SIM123",
        "TS_LIVE_ACCOUNT_ID": "",
    }
    assert TradeStationSimCredentials.from_env(env).sim_account_id == "SIM123"
    with pytest.raises(TradeStationConfigurationError, match="TS_SIM_ACCOUNT_ID"):
        TradeStationSimCredentials.from_env({})


def test_authentication_uses_trade_station_token_endpoint() -> None:
    session = FakeSession()
    client = TradeStationSimClient(credentials(), session=session)  # type: ignore[arg-type]
    assert client._refresh_token() == "sim-access-token"
    assert session.posts[0]["url"] == TOKEN_URL
    assert session.posts[0]["data"]["grant_type"] == "refresh_token"


def test_account_check_uses_only_sim_api_host_and_matches_configured_account() -> None:
    session = FakeSession(get_responses=[
        FakeResponse({"Accounts": [{"AccountID": "SIM123"}, {"AccountID": "OTHER"}]})
    ])
    client = TradeStationSimClient(credentials(), session=session)  # type: ignore[arg-type]
    account = client.verify_sim_account()
    assert account["AccountID"] == "SIM123"
    assert session.gets[0]["url"] == f"{SIM_API_BASE_URL}/brokerage/accounts"
    assert not session.gets[0]["url"].startswith("https://api.tradestation.com/v3")


def test_account_check_fails_closed_if_sim_account_is_not_listed() -> None:
    session = FakeSession(get_responses=[FakeResponse({"Accounts": [{"AccountID": "OTHER"}]})])
    client = TradeStationSimClient(credentials(), session=session)  # type: ignore[arg-type]
    with pytest.raises(TradeStationAPIError, match="not found"):
        client.verify_sim_account()


def test_get_balances_verifies_account_before_reading_balances() -> None:
    session = FakeSession(get_responses=[
        FakeResponse({"Accounts": [{"AccountID": "SIM123"}]}),
        FakeResponse({"Balances": []}),
    ])
    client = TradeStationSimClient(credentials(), session=session)  # type: ignore[arg-type]
    assert client.get_balances() == {"Balances": []}
    assert session.gets[1]["url"] == f"{SIM_API_BASE_URL}/brokerage/accounts/SIM123/balances"


def test_refreshes_access_token_once_after_unauthorized_response() -> None:
    session = FakeSession(get_responses=[
        FakeResponse({}, status_code=401),
        FakeResponse({"Accounts": [{"AccountID": "SIM123"}]}),
    ])
    client = TradeStationSimClient(credentials(), session=session)  # type: ignore[arg-type]
    assert client.verify_sim_account()[ "AccountID"] == "SIM123"
    assert len(session.posts) == 2
    assert len(session.gets) == 2


def test_does_not_leak_token_or_credentials_in_auth_error() -> None:
    class BrokenSession(FakeSession):
        def post(self, url: str, **kwargs: Any) -> FakeResponse:
            raise requests.ConnectionError("sensitive network detail")

    client = TradeStationSimClient(credentials(), session=BrokenSession())  # type: ignore[arg-type]
    with pytest.raises(TradeStationAPIError) as error:
        client._refresh_token()
    assert "secret" not in str(error.value)
    assert "refresh" not in str(error.value)
