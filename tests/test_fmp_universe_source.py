"""Tests for the optional FMP constituent source."""

from datetime import UTC
from typing import Any

import pytest
import requests

from scangrok.data.universe_sources import (
    FmpJsonSourceConfig,
    FmpUniverseSource,
)


class FakeResponse:
    def __init__(
        self,
        payload: Any,
        status_error: Exception | None = None,
    ) -> None:
        self.payload = payload
        self.status_error = status_error

    def raise_for_status(self) -> None:
        if self.status_error:
            raise self.status_error

    def json(self) -> Any:
        if isinstance(self.payload, Exception):
            raise self.payload
        return self.payload


class FakeSession:
    def __init__(self, response: FakeResponse) -> None:
        self.response = response
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def get(
        self,
        url: str,
        **kwargs: Any,
    ) -> FakeResponse:
        self.calls.append((url, kwargs))
        return self.response

@pytest.fixture
def configurations():
    return {
        "sp500": FmpJsonSourceConfig(
            endpoint="sp500-constituent",
            source_name="FMP S&P 500",
        )
    }


def test_fetches_sp500_constituents(configurations):
    session = FakeSession(
        FakeResponse([
            {"symbol": "AAPL"},
            {"symbol": "MSFT"},
            {"symbol": "NVDA"},
        ])
    )
    source = FmpUniverseSource("test-key", configurations, session)

    result = source.fetch("sp500")

    assert result.symbols == ("AAPL", "MSFT", "NVDA")
    assert result.source == "FMP S&P 500"
    assert result.retrieved_at.tzinfo == UTC


def test_sends_api_key_as_parameter(configurations):
    session = FakeSession(FakeResponse([{"symbol": "AAPL"}]))
    source = FmpUniverseSource("test-key", configurations, session)

    source.fetch("sp500")

    _, kwargs = session.calls[0]
    assert kwargs["params"] == {"apikey": "test-key"}


def test_endpoint_uses_stable_api(configurations):
    session = FakeSession(FakeResponse([{"symbol": "AAPL"}]))
    source = FmpUniverseSource("test-key", configurations, session)

    source.fetch("sp500")

    url, _ = session.calls[0]
    assert url == (
        "https://financialmodelingprep.com/stable/sp500-constituent"
    )


def test_unknown_list_rejected(configurations):
    source = FmpUniverseSource(
        "test-key",
        configurations,
        FakeSession(FakeResponse([])),
    )

    with pytest.raises(ValueError, match="No FMP configuration"):
        source.fetch("unknown")


def test_missing_api_key_rejected(configurations):
    with pytest.raises(ValueError, match="API key"):
        FmpUniverseSource("", configurations)


def test_http_error_reported(configurations):
    session = FakeSession(
        FakeResponse(
            [],
            status_error=requests.HTTPError("Unauthorized"),
        )
    )
    source = FmpUniverseSource("test-key", configurations, session)

    with pytest.raises(RuntimeError, match="FMP request failed"):
        source.fetch("sp500")


def test_empty_response_rejected(configurations):
    source = FmpUniverseSource(
        "test-key",
        configurations,
        FakeSession(FakeResponse([])),
    )

    with pytest.raises(RuntimeError, match="no constituent rows"):
        source.fetch("sp500")


def test_invalid_json_rejected(configurations):
    source = FmpUniverseSource(
        "test-key",
        configurations,
        FakeSession(FakeResponse(ValueError("invalid JSON"))),
    )

    with pytest.raises(RuntimeError):
        source.fetch("sp500")


def test_missing_symbol_is_preserved_for_audit(configurations):
    source = FmpUniverseSource(
        "test-key",
        configurations,
        FakeSession(FakeResponse([{"name": "Example Inc."}])),
    )

    result = source.fetch("sp500")

    assert result.symbols == ("",)


def test_non_list_payload_rejected(configurations):
    source = FmpUniverseSource(
        "test-key",
        configurations,
        FakeSession(FakeResponse({"symbol": "AAPL"})),
    )

    with pytest.raises(RuntimeError, match="no constituent rows"):
        source.fetch("sp500")