
"""Tests for HTTP CSV universe sources."""

from datetime import UTC
from unittest.mock import Mock

import pytest
import requests

from scangrok.data.universe_sources import (
    CsvSourceConfig,
    HttpCsvUniverseSource,
)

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
