
"""Tests for dynamic ticker-universe composition."""

from datetime import UTC, datetime

import pytest

from scangrok.data.universe_manager import (
    UniverseConfig,
    UniverseListData,
    UniverseManager,
    normalize_symbol,
)


class FakeUniverseSource:
    """Offline source used to test universe composition."""

    def __init__(self, symbols):
        self.symbols = symbols

    def fetch(self, list_name):
        if isinstance(self.symbols, Exception):
            raise self.symbols

        return UniverseListData(
            symbols=self.symbols,
            source=f"test_{list_name}",
            retrieved_at=datetime(2026, 12, 21, tzinfo=UTC),
        )


def test_combines_multiple_lists():
    config = UniverseConfig(
        active_lists=("sp500", "nasdaq100"),
    )
    sources = {
        "sp500": FakeUniverseSource(["AAPL", "MSFT", "NVDA"]),
        "nasdaq100": FakeUniverseSource(["MSFT", "AMZN", "META"]),
    }

    snapshot = UniverseManager(config, sources).build()

    assert snapshot.symbols == (
        "AAPL",
        "MSFT",
        "NVDA",
        "AMZN",
        "META",
    )


def test_duplicate_membership_is_preserved():
    config = UniverseConfig(active_lists=("sp500", "nasdaq100"))
    sources = {
        "sp500": FakeUniverseSource(["AAPL", "MSFT"]),
        "nasdaq100": FakeUniverseSource(["MSFT", "NVDA"]),
    }

    snapshot = UniverseManager(config, sources).build()

    assert snapshot.memberships["MSFT"] == ("sp500", "nasdaq100")
    assert snapshot.duplicate_symbols == ("MSFT",)


def test_custom_symbols_are_supported():
    config = UniverseConfig(
        active_lists=("custom",),
        custom_symbols=("aapl", " tsla ", "NVDA"),
    )

    snapshot = UniverseManager(config, {}).build()

    assert snapshot.symbols == ("AAPL", "TSLA", "NVDA")
    assert snapshot.sources["custom"] == "configuration"


def test_excluded_symbols_are_removed():
    config = UniverseConfig(
        active_lists=("sp500",),
        exclude_symbols=("MSFT",),
    )
    sources = {
        "sp500": FakeUniverseSource(["AAPL", "MSFT", "NVDA"]),
    }

    snapshot = UniverseManager(config, sources).build()

    assert snapshot.symbols == ("AAPL", "NVDA")
    assert snapshot.excluded_symbols == ("MSFT",)


def test_max_tickers_limits_final_universe():
    config = UniverseConfig(
        active_lists=("sp500",),
        max_tickers=2,
    )
    sources = {
        "sp500": FakeUniverseSource(["AAPL", "MSFT", "NVDA"]),
    }

    snapshot = UniverseManager(config, sources).build()

    assert snapshot.symbols == ("AAPL", "MSFT")
    assert snapshot.total_before_limit == 3


def test_zero_max_tickers_means_unlimited():
    config = UniverseConfig(
        active_lists=("sp500",),
        max_tickers=0,
    )
    sources = {
        "sp500": FakeUniverseSource(["AAPL", "MSFT", "NVDA"]),
    }

    snapshot = UniverseManager(config, sources).build()

    assert len(snapshot.symbols) == 3


def test_missing_source_is_reported():
    config = UniverseConfig(active_lists=("sp500",))

    snapshot = UniverseManager(config, {}).build()

    assert snapshot.symbols == ()
    assert "sp500" in snapshot.errors


def test_source_failure_does_not_stop_other_lists():
    config = UniverseConfig(active_lists=("sp500", "nasdaq100"))
    sources = {
        "sp500": FakeUniverseSource(RuntimeError("Source unavailable")),
        "nasdaq100": FakeUniverseSource(["AAPL", "NVDA"]),
    }

    snapshot = UniverseManager(config, sources).build()

    assert snapshot.symbols == ("AAPL", "NVDA")
    assert "sp500" in snapshot.errors


def test_invalid_symbols_are_reported():
    config = UniverseConfig(active_lists=("sp500",))
    sources = {
        "sp500": FakeUniverseSource(["AAPL", "BAD SYMBOL", "", "MSFT"]),
    }

    snapshot = UniverseManager(config, sources).build()

    assert snapshot.symbols == ("AAPL", "MSFT")
    assert snapshot.invalid_symbols["sp500"] == ("BAD SYMBOL", "")


def test_duplicate_within_same_list_is_removed():
    config = UniverseConfig(active_lists=("sp500",))
    sources = {
        "sp500": FakeUniverseSource(["AAPL", "aapl", "MSFT"]),
    }

    snapshot = UniverseManager(config, sources).build()

    assert snapshot.symbols == ("AAPL", "MSFT")
    assert snapshot.duplicate_symbols == ("AAPL",)


def test_source_provenance_is_recorded():
    config = UniverseConfig(active_lists=("sp500",))
    sources = {
        "sp500": FakeUniverseSource(["AAPL"]),
    }

    snapshot = UniverseManager(config, sources).build()

    assert snapshot.sources["sp500"] == "test_sp500"
    assert snapshot.retrieved_at["sp500"] == datetime(
        2026, 12, 21, tzinfo=UTC
    )


def test_symbol_normalization():
    assert normalize_symbol(" aapl ") == "AAPL"
    assert normalize_symbol("brk.b") == "BRK.B"
    assert normalize_symbol("BRK-B") == "BRK-B"


@pytest.mark.parametrize("symbol", ["", "BAD SYMBOL", "AAPL/USD", "$AAPL"])
def test_invalid_symbol_rejected(symbol):
    with pytest.raises(ValueError):
        normalize_symbol(symbol)


def test_invalid_max_tickers_rejected():
    with pytest.raises(ValueError):
        UniverseConfig(active_lists=("sp500",), max_tickers=-1)


def test_duplicate_active_lists_rejected():
    with pytest.raises(ValueError):
        UniverseConfig(active_lists=("sp500", "SP500"))


def test_invalid_config_type_rejected():
    with pytest.raises(TypeError):
        UniverseManager({}, {})
