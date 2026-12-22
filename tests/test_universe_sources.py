
"""Tests for HTTP CSV universe sources."""

from datetime import UTC
from unittest.mock import Mock

import pytest
import requests

from scangrok.data.universe_sources import (
    CsvSourceConfig,
    HttpCsvUniverseSource,
    IsharesHoldingsSource,
    IsharesSourceConfig,
)


class FakeResponse:
    def __init__(self, text: str) -> None:
        self.text = text

    def raise_for_status(self) -> None:
        return None


class FakeSession:
    def __init__(self, text: str) -> None:
        self.text = text

    def get(self, url: str, **kwargs: object) -> FakeResponse:
        return FakeResponse(self.text)


CSV_CONTENT = """Symbol,Company
AAPL,Apple Inc.
MSFT,Microsoft Corp.
NVDA,NVIDIA Corp.
"""


def make_source(
    csv_text=CSV_CONTENT,
    status_code=200,
    configurations=None,
):
    response = Mock()
    response.text = csv_text
    response.raise_for_status.return_value = None

    if status_code >= 400:
        response.raise_for_status.side_effect = requests.HTTPError(
            f"HTTP {status_code}"
        )

    session = Mock()
    session.get.return_value = response

    configs = configurations or {
        "sp500": CsvSourceConfig(
            url="https://example.com/sp500.csv",
            symbol_column="Symbol",
            source_name="test_sp500",
        )
    }

    return HttpCsvUniverseSource(configs, session), session


def test_fetches_csv_symbols():
    source, session = make_source()

    result = source.fetch("sp500")

    assert result.symbols == ("AAPL", "MSFT", "NVDA")
    session.get.assert_called_once()


def test_source_name_is_preserved():
    source, _ = make_source()

    result = source.fetch("sp500")

    assert result.source == "test_sp500"


def test_retrieval_timestamp_is_utc():
    source, _ = make_source()

    result = source.fetch("sp500")

    assert result.retrieved_at is not None
    assert result.retrieved_at.tzinfo == UTC


def test_column_matching_is_case_insensitive():
    configs = {
        "sp500": CsvSourceConfig(
            url="https://example.com/sp500.csv",
            symbol_column="symbol",
            source_name="test",
        )
    }
    source, _ = make_source(configurations=configs)

    result = source.fetch("sp500")

    assert result.symbols[0] == "AAPL"


def test_datahub_csv_header_handles_utf8_bom():
    source, _ = make_source(csv_text="\ufeffSymbol,Company\nAAPL,Apple\n")

    result = source.fetch("sp500")

    assert result.symbols == ("AAPL",)


def test_unknown_list_rejected():
    source, _ = make_source()

    with pytest.raises(ValueError, match="No CSV configuration"):
        source.fetch("nasdaq100")


def test_http_failure_becomes_runtime_error():
    source, _ = make_source(status_code=500)

    with pytest.raises(RuntimeError, match="Unable to download"):
        source.fetch("sp500")


def test_empty_csv_rejected():
    source, _ = make_source(csv_text="")

    with pytest.raises(RuntimeError, match="empty"):
        source.fetch("sp500")


def test_missing_symbol_column_rejected():
    source, _ = make_source(
        csv_text="Company,Exchange\nApple,NASDAQ\n"
    )

    with pytest.raises(RuntimeError, match="Column"):
        source.fetch("sp500")


def test_csv_without_data_rows_rejected():
    source, _ = make_source(csv_text="Symbol,Company\n")

    with pytest.raises(RuntimeError, match="no rows"):
        source.fetch("sp500")


def test_request_exception_is_reported():
    session = Mock()
    session.get.side_effect = requests.Timeout("Timed out")

    source = HttpCsvUniverseSource(
        {
            "sp500": CsvSourceConfig(
                url="https://example.com/sp500.csv",
                symbol_column="Symbol",
                source_name="test_sp500",
            )
        },
        session,
    )

    with pytest.raises(RuntimeError, match="Unable to download"):
        source.fetch("sp500")


def test_invalid_configuration_rejected():
    with pytest.raises(ValueError):
        CsvSourceConfig(
            url="",
            symbol_column="Symbol",
            source_name="test",
        )


def test_invalid_configurations_type_rejected():
    with pytest.raises(TypeError):
        HttpCsvUniverseSource([])


def test_ishares_source_skips_metadata_and_non_equity_rows():
    session = FakeSession(
        "Fund Name\niShares ETF\n"
        "Ticker,Name,Asset Class,Weight\n"
        "AAPL,Apple,Equity,1\n"
        "BIL,Cash,Cash,1\n"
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


def test_ishares_latest_holdings_csv_skips_fund_metadata():
    content = (
        'iShares Russell 1000 ETF\n'
        'Fund Holdings as of,"Dec 18, 2026"\n'
        'Inception Date,"May 15, 2000"\n'
        'Shares Outstanding,"122,850,000.00"\n'
        'Stock,"-"\n'
        'Bond,"-"\n'
        'Cash,"-"\n'
        'Other,"-"\n'
        '""\n'
        'Ticker,Name,Type,Sector,Asset Class,Market Value\n'
        'AAPL,APPLE,EQUITY,Technology,Equity,100\n'
        'BIL,CASH,EQUITY,Cash,Cash,50\n'
        'MSFT,MICROSOFT,EQUITY,Technology,Equity,90\n'
    )
    source = IsharesHoldingsSource(
        {
            "iwb": IsharesSourceConfig(
                url="https://example.test/latest-holdings.csv",
                source_name="IWB",
            )
        },
        session=FakeSession(content),
    )

    assert source.fetch("iwb").symbols == ("AAPL", "MSFT")


def test_ishares_source_rejects_html_response():
    source = IsharesHoldingsSource(
        {
            "iwb": IsharesSourceConfig(
                url="https://example.test/latest-holdings.csv",
                source_name="IWB",
            )
        },
        session=FakeSession(
            "<!DOCTYPE html><html><body>Access denied</body></html>"
        ),
    )

    with pytest.raises(RuntimeError, match="is HTML, not CSV"):
        source.fetch("iwb")


def test_ishares_header_handles_utf8_bom():
    source = IsharesHoldingsSource(
        {
            "iwb": IsharesSourceConfig(
                url="https://example.test/iwb.csv",
                source_name="IWB",
            )
        },
        session=FakeSession(
            "\ufeffTicker,Name,Asset Class\nAAPL,Apple,Equity\n"
        ),
    )

    assert source.fetch("iwb").symbols == ("AAPL",)


def test_ishares_source_is_case_insensitive():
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
def test_ishares_normalizes_share_class_tickers():
    content = (
        "Ticker,Name,Asset Class\n"
        "BRK B,Berkshire Hathaway,Equity\n"
        "HEI A,Heico,Equity\n"
        "MOG A,Moog,Equity\n"
        "UHAL B,U-Haul,Equity\n"
        "BF B,Brown-Forman,Equity\n"
        "BF A,Brown-Forman,Equity\n"
        "LEN B,Lennar,Equity\n"
    )

    source = IsharesHoldingsSource(
        {
            "iwb": IsharesSourceConfig(
                url="https://example.test/iwb.csv",
                source_name="IWB",
            )
        },
        session=FakeSession(content),
    )

    result = source.fetch("iwb")

    assert result.symbols == (
        "BRK.B",
        "HEI.A",
        "MOG.A",
        "UHAL.B",
        "BF.B",
        "BF.A",
        "LEN.B",
    )
def test_ishares_does_not_rewrite_unrecognized_ticker_spacing():
    content = (
        "Ticker,Name,Asset Class\n"
        "BAD TICKER X,Unknown Company,Equity\n"
    )

    source = IsharesHoldingsSource(
        {
            "iwb": IsharesSourceConfig(
                url="https://example.test/iwb.csv",
                source_name="IWB",
            )
        },
        session=FakeSession(content),
    )

    result = source.fetch("iwb")

    assert result.symbols == ("BAD TICKER X",)    