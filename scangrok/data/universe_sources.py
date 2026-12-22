"""HTTP CSV adapters for dynamic ticker-universe sources."""

from __future__ import annotations

import csv
import io
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Protocol

import requests

from scangrok.data.universe_manager import UniverseListData


class HttpResponse(Protocol):
    """Minimal HTTP response interface used by universe sources."""

    text: str

    def raise_for_status(self) -> None: ...

    def json(self) -> Any: ...


class HttpSession(Protocol):
    """Minimal HTTP session interface used by universe sources."""

    def get(self, url: str, **kwargs: Any) -> HttpResponse: ...

@dataclass(frozen=True)
class CsvSourceConfig:
    """Configuration for one remote CSV constituent list."""

    url: str
    symbol_column: str
    source_name: str
    timeout_seconds: float = 20.0

    def __post_init__(self) -> None:
        if not self.url.strip():
            raise ValueError("CSV source URL cannot be empty.")

        if not self.symbol_column.strip():
            raise ValueError("CSV symbol column cannot be empty.")

        if not self.source_name.strip():
            raise ValueError("CSV source name cannot be empty.")

        if self.timeout_seconds <= 0:
            raise ValueError("Timeout must be greater than zero.")


class HttpCsvUniverseSource:
    """Fetch ticker lists from configurable HTTP CSV endpoints."""

    def __init__(
        self,
        configurations: Mapping[str, CsvSourceConfig],
        session: HttpSession | None = None,
    ) -> None:
        if not isinstance(configurations, Mapping):
            raise TypeError("configurations must be a mapping.")

        self.configurations = {
            name.strip().lower(): config
            for name, config in configurations.items()
        }
        self.session = session or requests.Session()

    def fetch(self, list_name: str) -> UniverseListData:
        """Download and parse one configured ticker list."""

        normalized_name = list_name.strip().lower()
        config = self.configurations.get(normalized_name)

        if config is None:
            raise ValueError(
                f"No CSV configuration found for {normalized_name!r}."
            )

        try:
            response = self.session.get(
                config.url,
                timeout=config.timeout_seconds,
            )
            response.raise_for_status()
        except requests.RequestException as exc:
            raise RuntimeError(
                f"Unable to download {normalized_name}: {exc}"
            ) from exc

        if not response.text.strip():
            raise RuntimeError(
                f"CSV response for {normalized_name} is empty."
            )

        reader = csv.DictReader(io.StringIO(response.text))

        if not reader.fieldnames:
            raise RuntimeError(
                f"CSV response for {normalized_name} has no header."
            )

        normalized_headers = {
            header.lstrip("\ufeff").strip().lower(): header
            for header in reader.fieldnames
            if header
        }

        requested_column = config.symbol_column.strip().lower()
        actual_column = normalized_headers.get(requested_column)

        if actual_column is None:
            raise RuntimeError(
                f"Column {config.symbol_column!r} was not found "
                f"in the {normalized_name} CSV."
            )

        symbols = tuple(
            (row.get(actual_column) or "").strip()
            for row in reader
        )

        if not symbols:
            raise RuntimeError(
                f"CSV response for {normalized_name} contains no rows."
            )

        return UniverseListData(
            symbols=symbols,
            source=config.source_name,
            retrieved_at=datetime.now(UTC),
        )
        
@dataclass(frozen=True)
class FmpJsonSourceConfig:
    """Configuration for one FMP JSON constituent endpoint."""

    endpoint: str
    symbol_field: str = "symbol"
    source_name: str = "Financial Modeling Prep"
    timeout_seconds: float = 20.0

    def __post_init__(self) -> None:
        if not self.endpoint.strip():
            raise ValueError("FMP endpoint cannot be empty.")

        if not self.symbol_field.strip():
            raise ValueError("FMP symbol field cannot be empty.")

        if not self.source_name.strip():
            raise ValueError("FMP source name cannot be empty.")

        if (
            isinstance(self.timeout_seconds, bool)
            or self.timeout_seconds <= 0
        ):
            raise ValueError("Timeout must be greater than zero.")


class FmpUniverseSource:
    """Fetch index constituents from configured FMP JSON endpoints."""

    BASE_URL = "https://financialmodelingprep.com/stable"

    def __init__(
        self,
        api_key: str,
        configurations: Mapping[str, FmpJsonSourceConfig],
        session: HttpSession | None = None,
    ) -> None:
        if not isinstance(api_key, str) or not api_key.strip():
            raise ValueError("A non-empty FMP API key is required.")

        if not isinstance(configurations, Mapping):
            raise TypeError("configurations must be a mapping.")

        self.api_key = api_key.strip()
        self.configurations = {
            name.strip().lower(): config
            for name, config in configurations.items()
        }
        self.session = session or requests.Session()

    def fetch(self, list_name: str) -> UniverseListData:
        """Fetch one configured constituent list."""

        if not isinstance(list_name, str):
            raise TypeError("list_name must be a string.")

        normalized_name = list_name.strip().lower()
        config = self.configurations.get(normalized_name)

        if config is None:
            raise ValueError(
                f"No FMP configuration found for {normalized_name!r}."
            )

        url = f"{self.BASE_URL}/{config.endpoint.lstrip('/')}"

        try:
            response = self.session.get(
                url,
                params={"apikey": self.api_key},
                timeout=config.timeout_seconds,
            )
            response.raise_for_status()
            payload = response.json()
        except requests.RequestException as exc:
            raise RuntimeError(
                f"FMP request failed for {normalized_name}: {exc}"
            ) from exc
        except ValueError as exc:
            raise RuntimeError(
                f"FMP returned invalid JSON for {normalized_name}."
            ) from exc

        if not isinstance(payload, list) or not payload:
            raise RuntimeError(
                f"FMP returned no constituent rows for {normalized_name}."
            )

        symbols: list[str] = []

        for row in payload:
            if not isinstance(row, dict):
                raise TypeError(
                    f"FMP returned an invalid row for {normalized_name}."
                )

            symbol = row.get(config.symbol_field)

            # Preserve malformed/missing values so UniverseManager can
            # record them in its invalid_symbols audit field.
            symbols.append(symbol if isinstance(symbol, str) else "")

        return UniverseListData(
            symbols=tuple(symbols),
            source=config.source_name,
            retrieved_at=datetime.now(UTC),
        )

@dataclass(frozen=True)
class IsharesSourceConfig:
    """Configuration for one iShares ETF holdings CSV."""

    url: str
    source_name: str
    timeout_seconds: float = 30.0
    ticker_column: str = "Ticker"
    asset_class_column: str = "Asset Class"
    equity_asset_class: str = "Equity"

    def __post_init__(self) -> None:
        if not isinstance(self.url, str) or not self.url.strip():
            raise ValueError("iShares URL cannot be empty.")

        if not isinstance(self.source_name, str) or not self.source_name.strip():
            raise ValueError("iShares source name cannot be empty.")

        if (
            isinstance(self.timeout_seconds, bool)
            or self.timeout_seconds <= 0
        ):
            raise ValueError("Timeout must be greater than zero.")

        if not self.ticker_column.strip():
            raise ValueError("Ticker column cannot be empty.")

        if not self.asset_class_column.strip():
            raise ValueError("Asset class column cannot be empty.")

        if not self.equity_asset_class.strip():
            raise ValueError("Equity asset class cannot be empty.")




def _normalize_ishares_ticker(value: str) -> str:
    """Convert iShares share-class notation to canonical ticker notation."""
    ticker = value.strip().upper()
    match = re.fullmatch(r"([A-Z][A-Z0-9]*) ([A-Z])", ticker)
    if match:
        return f"{match.group(1)}.{match.group(2)}"
    return ticker

class IsharesHoldingsSource:
    """Fetch equity ticker symbols from iShares holdings CSV files.

    iShares CSV files may contain metadata before the actual CSV header.
    This adapter locates the header row and retains only equity holdings.
    """

    def __init__(
        self,
        configurations: Mapping[str, IsharesSourceConfig],
        session: HttpSession | None = None,
    ) -> None:
        if not isinstance(configurations, Mapping):
            raise TypeError("configurations must be a mapping.")

        normalized: dict[str, IsharesSourceConfig] = {}

        for name, config in configurations.items():
            if not isinstance(name, str):
                raise TypeError("Configuration names must be strings.")

            if not isinstance(config, IsharesSourceConfig):
                raise TypeError(
                    "Each configuration must be an IsharesSourceConfig."
                )

            normalized_name = name.strip().lower()

            if not normalized_name:
                raise ValueError("Configuration names cannot be empty.")

            if normalized_name in normalized:
                raise ValueError(
                    f"Duplicate iShares configuration: {normalized_name!r}."
                )

            normalized[normalized_name] = config

        self.configurations = normalized
        self.session = session or requests.Session()

    def fetch(self, list_name: str) -> UniverseListData:
        """Download one holdings file and return equity ticker symbols."""

        if not isinstance(list_name, str):
            raise TypeError("list_name must be a string.")

        normalized_name = list_name.strip().lower()
        config = self.configurations.get(normalized_name)

        if config is None:
            raise ValueError(
                f"No iShares configuration found for {normalized_name!r}."
            )

        try:
            response = self.session.get(
                config.url,
                timeout=config.timeout_seconds,
            )
            response.raise_for_status()
        except requests.RequestException as exc:
            raise RuntimeError(
                f"Unable to download iShares holdings for "
                f"{normalized_name}: {exc}"
            ) from exc

        response_text = response.text.strip()
        if not response_text:
            raise RuntimeError(
                f"iShares response for {normalized_name} is empty."
            )

        if response_text[:256].lower().startswith(
            ("<!doctype html", "<html", "\\ufeff<!doctype html", "\\ufeff<html")
        ):
            raise RuntimeError(
                f"iShares response for {normalized_name} is HTML, not CSV. "
                "Check the holdings download URL."
            )

        rows = list(csv.reader(io.StringIO(response.text)))

        if not rows:
            raise RuntimeError(
                f"iShares response for {normalized_name} has no rows."
            )

        ticker_column = config.ticker_column.strip().lower()
        asset_column = config.asset_class_column.strip().lower()

        header_index: int | None = None
        header: list[str] = []

        for index, row in enumerate(rows):
            normalized_headers = [
                value.lstrip("\ufeff").strip().lower() for value in row
            ]

            if (
                ticker_column in normalized_headers
                and asset_column in normalized_headers
            ):
                header_index = index
                header = normalized_headers
                break

        if header_index is None:
            raise RuntimeError(
                f"Could not find ticker and asset class columns in "
                f"iShares holdings for {normalized_name}."
            )

        ticker_index = header.index(ticker_column)
        asset_index = header.index(asset_column)
        equity_value = config.equity_asset_class.strip().lower()

        symbols: list[str] = []

        for row in rows[header_index + 1:]:
            if len(row) <= max(ticker_index, asset_index):
                continue

            ticker = _normalize_ishares_ticker(row[ticker_index])
            asset_class = row[asset_index].strip().lower()

            if not ticker or asset_class != equity_value:
                continue

            symbols.append(ticker)

        if not symbols:
            raise RuntimeError(
                f"No equity holdings found for {normalized_name}."
            )

        return UniverseListData(
            symbols=tuple(symbols),
            source=config.source_name,
            retrieved_at=datetime.now(UTC),
        )

class DynamicEquityUniverseSource:
    """Compose mutually exclusive S&P 500, Russell 1000 ex-S&P 500 and Mid-Cap lists.

    DataHub supplies the S&P 500 reference set. iShares IWB/IWR holdings
    are used as practical ETF-holdings proxies, not official index files.
    The raw provider adapters remain unfiltered except for iShares equity
    asset class; tradeability filters belong in a later scanner stage.
    """

    def __init__(
        self,
        sp500_source: HttpCsvUniverseSource,
        ishares_source: IsharesHoldingsSource,
        include_midcap: bool = False,
    ) -> None:
        if not isinstance(sp500_source, HttpCsvUniverseSource):
            raise TypeError("sp500_source must be an HttpCsvUniverseSource.")
        if not isinstance(ishares_source, IsharesHoldingsSource):
            raise TypeError("ishares_source must be an IsharesHoldingsSource.")
        if not isinstance(include_midcap, bool):
            raise TypeError("include_midcap must be boolean.")

        self.sp500_source = sp500_source
        self.ishares_source = ishares_source
        self.include_midcap = include_midcap
        self._cache: dict[str, UniverseListData] = {}

    def begin_build(self) -> None:
        """Clear memoized provider results before a new universe refresh."""
        self._cache.clear()

    def _get(self, key: str, loader: Any) -> UniverseListData:
        if key not in self._cache:
            self._cache[key] = loader()
        return self._cache[key]

    def fetch(self, list_name: str) -> UniverseListData:
        """Return one derived list, fetching each raw source at most once."""

        if not isinstance(list_name, str):
            raise TypeError("list_name must be a string.")

        name = list_name.strip().lower()

        if name == "sp500":
            return self._get(
                "sp500",
                lambda: self.sp500_source.fetch("sp500"),
            )

        if name == "midcap":
            if not self.include_midcap:
                raise ValueError("Mid-Cap universe is not enabled.")
            holdings = self._get(
                "iwr",
                lambda: self.ishares_source.fetch("iwr"),
            )
            sp500 = self._get(
                "sp500",
                lambda: self.sp500_source.fetch("sp500"),
            )
            sp500_symbols = {
                symbol.strip().upper() for symbol in sp500.symbols
            }
            symbols = tuple(
                symbol for symbol in holdings.symbols
                if symbol.strip().upper() not in sp500_symbols
            )
            timestamps = [
                value for value in (
                    holdings.retrieved_at,
                    sp500.retrieved_at,
                ) if value is not None
            ]
            return UniverseListData(
                symbols=symbols,
                source="iShares IWR equity holdings minus S&P 500",
                retrieved_at=max(timestamps) if timestamps else datetime.now(UTC),
            )

        if name == "russell1000_ex_sp500":
            iwb = self._get(
                "iwb",
                lambda: self.ishares_source.fetch("iwb"),
            )
            sp500 = self._get(
                "sp500",
                lambda: self.sp500_source.fetch("sp500"),
            )
            excluded = {symbol.strip().upper() for symbol in sp500.symbols}
            if self.include_midcap:
                iwr = self._get(
                    "iwr",
                    lambda: self.ishares_source.fetch("iwr"),
                )
                excluded.update(
                    symbol.strip().upper() for symbol in iwr.symbols
                )

            symbols = tuple(
                symbol for symbol in iwb.symbols
                if symbol.strip().upper() not in excluded
            )
            timestamps = [
                value for value in (
                    iwb.retrieved_at,
                    sp500.retrieved_at,
                ) if value is not None
            ]
            if self.include_midcap and iwr.retrieved_at is not None:
                timestamps.append(iwr.retrieved_at)
            return UniverseListData(
                symbols=symbols,
                source=(
                    "iShares IWB equity holdings minus S&P 500"
                    + (" and IWR Mid-Cap" if self.include_midcap else "")
                ),
                retrieved_at=max(timestamps) if timestamps else datetime.now(UTC),
            )

        raise ValueError(f"Unknown dynamic universe list: {name!r}.")


