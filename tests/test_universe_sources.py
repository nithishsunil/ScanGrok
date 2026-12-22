"""Tests for HTTP CSV and iShares holdings source adapters."""

from typing import Any

import pytest

from scangrok.data.universe_sources import (
    HttpCsvUniverseSource,
    IsharesHoldingsSource,
    IsharesSourceConfig,
)


class FakeResponse:
    def __init__(self, text: str, error: Exception | None = None) -> None:
        self.text = text
        self.error = error

    def raise_for_status(self) -> None:
        if self.error:
            raise self.error


class FakeSession:
    def __init__(self, text: str) -> None:
        self.text = text
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def get(self, url: str, **kwargs: Any) -> FakeResponse:
        self.calls.append((url, kwargs))
        return FakeResponse(self.text)


def test_csv_source_reads_symbol_column():
    from scangrok.data.universe_sources import CsvSourceConfig

    session = FakeSession("Symbol,Name\nAAPL,Apple\nMSFT,Microsoft\n")
    source = HttpCsvUniverseSource(
        {
            "sp500": CsvSourceConfig(
                url="https://example.test/sp500.csv",
                symbol_column="Symbol",
                source_name="Test S&P 500",
            )
        },
        session=session,
    )

    result = source.fetch("sp500")

    assert result.symbols == ("AAPL", "MSFT")
    assert result.source == "Test S&P 500"
    assert len(session.calls) == 1


def test_ishares_source_skips_metadata_and_non_equity_rows():
    session = FakeSession(
        "Fund Name\niShares ETF\n"
        "Ticker,Name,Asset Class,Weight\n"
        "AAPL,Apple,Equity,1\n"
        "BIL,Cash,Cash,1\n"
        ",Blank,Equity,0\n"
        "MSFT,Microsoft,Equity,1\n"
    )
    source = IsharesHoldingsSource(
        {
            "iwb": IsharesSourceConfig(
                url="https://example.test/iwb.csv",
                source_name="iShares IWB equity holdings",
            )
        },
        session=session,
    )

    result = source.fetch("iwb")

    assert result.symbols == ("AAPL", "MSFT")
    assert result.source == "iShares IWB equity holdings"


def test_ishares_source_is_case_insensitive_for_header_and_asset_class():
    session = FakeSession(
        "ticker,name,asset class\nAAPL,Apple,EQUITY\nBIL,Cash,CASH\n"
    )
    source = IsharesHoldingsSource(
        {
            "iwr": IsharesSourceConfig(
                url="https://example.test/iwr.csv",
                source_name="IWR",
            )
        },
        session=session,
    )

    assert source.fetch("iwr").symbols == ("AAPL",)


def test_ishares_source_rejects_missing_columns():
    source = IsharesHoldingsSource(
        {
            "iwb": IsharesSourceConfig(
                url="https://example.test/iwb.csv",
                source_name="IWB",
            )
        },
        session=FakeSession("Ticker,Name\nAAPL,Apple\n"),
    )

    with pytest.raises(RuntimeError, match="Could not find"):
        source.fetch("iwb")


def test_ishares_source_rejects_no_equity_holdings():
    source = IsharesHoldingsSource(
        {
            "iwb": IsharesSourceConfig(
                url="https://example.test/iwb.csv",
                source_name="IWB",
            )
        },
        session=FakeSession(
            "Ticker,Name,Asset Class\nBIL,Cash,Cash\n"
        ),
    )

    with pytest.raises(RuntimeError, match="No equity holdings"):
        source.fetch("iwb")


def test_ishares_source_rejects_unknown_list():
    source = IsharesHoldingsSource({}, session=FakeSession(""))

    with pytest.raises(ValueError, match="No iShares configuration"):
        source.fetch("unknown")
