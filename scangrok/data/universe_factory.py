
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
    FmpJsonSourceConfig,
    FmpUniverseSource,
    HttpSession,
)


def create_universe_service(
    settings_path: str | Path = "config/settings.yaml",
    env_path: str | Path = ".env",
    session: HttpSession | None = None,
) -> UniverseService:
    """Construct the universe service from application settings.

    The optional session supports deterministic tests and custom HTTP
    transport. No HTTP request is made during factory construction.
    """

    settings = load_settings(
        settings_path=settings_path,
        env_path=env_path,
    )

    universe = settings.get("universe")
    if not isinstance(universe, Mapping):
        raise TypeError("Invalid universe configuration.")

    active_lists = universe.get("active_lists")
    if not isinstance(active_lists, list):
        raise TypeError("universe.active_lists must be a list.")

    custom_symbols = universe.get("custom_symbols", [])
    exclude_symbols = universe.get("exclude_symbols", [])
    max_tickers = universe.get("max_tickers", 0)

    if not isinstance(custom_symbols, list):
        raise TypeError("universe.custom_symbols must be a list.")

    if not isinstance(exclude_symbols, list):
        raise TypeError("universe.exclude_symbols must be a list.")

    config = UniverseConfig(
        active_lists=tuple(active_lists),
        custom_symbols=tuple(custom_symbols),
        exclude_symbols=tuple(exclude_symbols),
        max_tickers=max_tickers,
    )

    providers = universe.get("providers", {})
    if not isinstance(providers, Mapping):
        raise TypeError("universe.providers must be a mapping.")

    fmp_settings = providers.get("fmp", {})
    if not isinstance(fmp_settings, Mapping):
        raise TypeError("FMP provider settings must be a mapping.")

    sources: dict[str, FmpUniverseSource] = {}
    fmp_configurations: dict[str, FmpJsonSourceConfig] = {}

    if fmp_settings.get("enabled", False):
        credentials = settings.get("credentials", {})
        if not isinstance(credentials, Mapping):
            raise ValueError("Credentials configuration is invalid.")

        api_key = credentials.get("fmp_api_key", "")
        if not isinstance(api_key, str) or not api_key.strip():
            raise ValueError("FMP_API_KEY is required when FMP is enabled.")

        list_settings = fmp_settings.get("lists", {})
        if not isinstance(list_settings, Mapping):
            raise ValueError("FMP lists configuration must be a mapping.")

        timeout_seconds = fmp_settings.get("timeout_seconds", 20)

        if (
            isinstance(timeout_seconds, bool)
            or not isinstance(timeout_seconds, (int, float))
            or timeout_seconds <= 0
        ):
            raise ValueError("FMP timeout_seconds must be positive.")

        fmp_configurations: dict[str, FmpJsonSourceConfig] = {}

        for list_name, list_config in list_settings.items():
            if not isinstance(list_name, str):
                raise TypeError("FMP list names must be strings.")

            if not isinstance(list_config, Mapping):
                raise TypeError(
                    f"FMP configuration for {list_name} must be a mapping."
                )

            endpoint = list_config.get("endpoint")
            symbol_field = list_config.get("symbol_field", "symbol")
            source_name = list_config.get(
                "source_name",
                "Financial Modeling Prep",
            )

            if not all(
                isinstance(value, str) and value.strip()
                for value in (endpoint, symbol_field, source_name)
            ):
                raise ValueError(
                    f"Invalid FMP configuration for {list_name}."
                )

            fmp_configurations[list_name.strip().lower()] = (
                FmpJsonSourceConfig(
                    endpoint=endpoint,
                    symbol_field=symbol_field,
                    source_name=source_name,
                    timeout_seconds=float(timeout_seconds),
                )
            )

        if fmp_configurations:
            fmp_source = FmpUniverseSource(
                api_key=api_key,
                configurations=fmp_configurations,
                session=session,
            )
            
            # UniverseManager looks up sources by universe list name.
            # One FMP adapter can serve multiple configured lists.
            for list_name in fmp_configurations:
                sources[list_name] = fmp_source

    active_non_custom = set(config.active_lists) - {"custom"}

    if active_non_custom and not sources:
        raise ValueError(
            "Active external universe lists require an enabled provider."
        )

    configured_lists = set(fmp_configurations)

    missing_lists = active_non_custom - configured_lists

    if missing_lists:
        raise ValueError(
            "No FMP configuration found for active lists: "
            + ", ".join(sorted(missing_lists))
        )

    manager = UniverseManager(
        config=config,
        sources=sources,
    )

    cache_settings = universe.get("cache", {})
    if not isinstance(cache_settings, Mapping):
        raise TypeError("universe.cache must be a mapping.")

    cache_enabled = cache_settings.get("enabled", True)
    if not isinstance(cache_enabled, bool):
        raise TypeError("universe.cache.enabled must be boolean.")

    cache: UniverseCache | None = None

    if cache_enabled:
        cache_directory = cache_settings.get(
            "directory",
            "output/cache/universe",
        )
        ttl_hours: Any = cache_settings.get("ttl_hours", 24)

        if not isinstance(cache_directory, str) or not cache_directory.strip():
            raise ValueError("Universe cache directory must be a string.")

        cache = UniverseCache(
            directory=cache_directory,
            ttl_hours=ttl_hours,
        )

    return UniverseService(
        manager=manager,
        cache=cache,
        cache_enabled=cache_enabled,
    )
