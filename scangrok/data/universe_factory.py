
"""Build the configured ScanGrok universe service."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from scangrok.data.config_loader import load_settings
from scangrok.data.universe_cache import UniverseCache
from scangrok.data.universe_manager import UniverseConfig, UniverseManager
from scangrok.data.universe_service import UniverseService
from scangrok.data.universe_sources import (
    CsvSourceConfig,
    DynamicEquityUniverseSource,
    HttpCsvUniverseSource,
    HttpSession,
    IsharesHoldingsSource,
    IsharesSourceConfig,
)


def _mapping(value: Any, field: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{field} must be a mapping.")
    return value


def _positive_timeout(value: Any, field: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or value <= 0
    ):
        raise ValueError(f"{field} must be positive.")
    return float(value)


def create_universe_service(
    settings_path: str | Path = "config/settings.yaml",
    env_path: str | Path = ".env",
    session: HttpSession | None = None,
) -> UniverseService:
    """Construct the universe service from DataHub and iShares settings."""

    settings = load_settings(settings_path=settings_path, env_path=env_path)
    universe = _mapping(settings.get("universe"), "universe")

    active_lists_value = universe.get("active_lists")
    if not isinstance(active_lists_value, list):
        raise TypeError("universe.active_lists must be a list.")
    active_lists = tuple(
        name.strip().lower() for name in active_lists_value
    )

    custom_symbols = universe.get("custom_symbols", [])
    exclude_symbols = universe.get("exclude_symbols", [])
    if not isinstance(custom_symbols, list):
        raise TypeError("universe.custom_symbols must be a list.")
    if not isinstance(exclude_symbols, list):
        raise TypeError("universe.exclude_symbols must be a list.")

    config = UniverseConfig(
        active_lists=active_lists,
        custom_symbols=tuple(custom_symbols),
        exclude_symbols=tuple(exclude_symbols),
        max_tickers=universe.get("max_tickers", 0),
    )

    providers = _mapping(universe.get("providers", {}), "universe.providers")
    external_lists = set(config.active_lists) - {"custom"}
    supported_lists = {"sp500", "russell1000_ex_sp500", "midcap"}
    unsupported = external_lists - supported_lists
    if unsupported:
        raise ValueError(
            "Unsupported active universe lists: "
            + ", ".join(sorted(unsupported))
        )

    sources: dict[str, DynamicEquityUniverseSource] = {}
    if external_lists:
        datahub = _mapping(
            providers.get("datahub", {}),
            "universe.providers.datahub",
        )
        ishares = _mapping(
            providers.get("ishares", {}),
            "universe.providers.ishares",
        )
        if datahub.get("enabled", True) is not True:
            raise ValueError("DataHub must be enabled for the S&P 500 source.")
        if (
            external_lists & {"russell1000_ex_sp500", "midcap"}
            and ishares.get("enabled", True) is not True
        ):
            raise ValueError(
                "iShares must be enabled for Russell/Mid-Cap sources."
            )

        datahub_timeout = _positive_timeout(
            datahub.get("timeout_seconds", 20),
            "DataHub timeout_seconds",
        )
        ishares_timeout = _positive_timeout(
            ishares.get("timeout_seconds", 30),
            "iShares timeout_seconds",
        )
        sp500_url = datahub.get(
            "sp500_url",
            "https://raw.githubusercontent.com/datasets/s-and-p-500-companies/main/data/constituents.csv",
        )
        symbol_column = datahub.get("symbol_column", "Symbol")
        if not isinstance(sp500_url, str) or not sp500_url.strip():
            raise ValueError("DataHub sp500_url must be a non-empty string.")
        if not isinstance(symbol_column, str) or not symbol_column.strip():
            raise ValueError("DataHub symbol_column must be a non-empty string.")

        iwb_url = ishares.get("iwb_url", "")
        iwr_url = ishares.get("iwr_url", "")
        if "russell1000_ex_sp500" in external_lists and (
            not isinstance(iwb_url, str) or not iwb_url.strip()
        ):
            raise ValueError("iShares iwb_url is required for Russell 1000.")
        if "midcap" in external_lists and (
            not isinstance(iwr_url, str) or not iwr_url.strip()
        ):
            raise ValueError("iShares iwr_url is required for Mid-Cap.")

        csv_source = HttpCsvUniverseSource(
            {
                "sp500": CsvSourceConfig(
                    url=sp500_url,
                    symbol_column=symbol_column,
                    source_name="DataHub S&P 500 constituents",
                    timeout_seconds=datahub_timeout,
                )
            },
            session=session,
        )
        iShares_configs: dict[str, IsharesSourceConfig] = {}
        if isinstance(iwb_url, str) and iwb_url.strip():
            iShares_configs["iwb"] = IsharesSourceConfig(
                url=iwb_url,
                source_name="iShares IWB equity holdings",
                timeout_seconds=ishares_timeout,
            )
        if isinstance(iwr_url, str) and iwr_url.strip():
            iShares_configs["iwr"] = IsharesSourceConfig(
                url=iwr_url,
                source_name="iShares IWR equity holdings",
                timeout_seconds=ishares_timeout,
            )

        dynamic_source = DynamicEquityUniverseSource(
            sp500_source=csv_source,
            ishares_source=IsharesHoldingsSource(
                iShares_configs,
                session=session,
            ),
            include_midcap="midcap" in external_lists,
        )
        sources = {name: dynamic_source for name in external_lists}

    manager = UniverseManager(config=config, sources=sources)

    cache_settings = _mapping(
        universe.get("cache", {}),
        "universe.cache",
    )
    cache_enabled = cache_settings.get("enabled", True)
    if not isinstance(cache_enabled, bool):
        raise TypeError("universe.cache.enabled must be boolean.")

    cache: UniverseCache | None = None
    if cache_enabled:
        cache_directory = cache_settings.get(
            "directory", "output/cache/universe"
        )
        if not isinstance(cache_directory, str) or not cache_directory.strip():
            raise ValueError("Universe cache directory must be a string.")
        cache = UniverseCache(
            directory=cache_directory,
            ttl_hours=cache_settings.get("ttl_hours", 24),
        )

    return UniverseService(
        manager=manager,
        cache=cache,
        cache_enabled=cache_enabled,
    )
