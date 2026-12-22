
"""Load and validate ScanGrok application configuration."""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv


class ConfigurationError(ValueError):
    """Raised when ScanGrok configuration is invalid."""


def load_settings(
    settings_path: str | Path = "config/settings.yaml",
    env_path: str | Path = ".env",
) -> dict[str, Any]:
    """Load YAML settings and environment credentials."""

    settings_file = Path(settings_path)
    environment_file = Path(env_path)

    if not settings_file.is_file():
        raise ConfigurationError(
            f"Settings file does not exist: {settings_file}"
        )

    load_dotenv(dotenv_path=environment_file, override=False)

    try:
        with settings_file.open("r", encoding="utf-8") as file:
            settings = yaml.safe_load(file)
    except yaml.YAMLError as exc:
        raise ConfigurationError(
            f"Invalid YAML configuration: {exc}"
        ) from exc

    if not isinstance(settings, Mapping):
        raise ConfigurationError(
            "Settings file must contain a YAML mapping."
        )

    settings = dict(settings)

    universe = settings.get("universe")
    if not isinstance(universe, Mapping):
        raise ConfigurationError(
            "The universe configuration section is required."
        )

    active_lists = universe.get("active_lists")
    if (
        not isinstance(active_lists, list)
        or not active_lists
        or any(
            not isinstance(name, str) or not name.strip()
            for name in active_lists
        )
    ):
        raise ConfigurationError(
            "universe.active_lists must be a non-empty list of names."
        )

    if len({name.strip().lower() for name in active_lists}) != len(
        active_lists
    ):
        raise ConfigurationError(
            "Duplicate active universe lists are not allowed."
        )

    cache = universe.get("cache")
    if not isinstance(cache, Mapping):
        raise ConfigurationError(
            "universe.cache configuration is required."
        )

    ttl_hours = cache.get("ttl_hours")
    if (
        isinstance(ttl_hours, bool)
        or not isinstance(ttl_hours, (int, float))
        or ttl_hours <= 0
    ):
        raise ConfigurationError(
            "universe.cache.ttl_hours must be greater than zero."
        )

    providers = universe.get("providers")
    if not isinstance(providers, Mapping):
        raise ConfigurationError(
            "universe.providers configuration is required."
        )

    fmp = providers.get("fmp", {})
    if not isinstance(fmp, Mapping):
        raise ConfigurationError(
            "universe.providers.fmp must be a mapping."
        )

    fmp_enabled = fmp.get("enabled", False)
    if not isinstance(fmp_enabled, bool):
        raise ConfigurationError(
            "universe.providers.fmp.enabled must be boolean."
        )

    settings["credentials"] = {
        "fmp_api_key": os.getenv("FMP_API_KEY", "").strip(),
        "public_account_number": os.getenv(
            "PUBLIC_ACCOUNT_NUMBER", ""
        ).strip(),
        "public_secret_key": os.getenv(
            "PUBLIC_SECRET_KEY", ""
        ).strip(),
    }

    if fmp_enabled and not settings["credentials"]["fmp_api_key"]:
        raise ConfigurationError(
            "FMP is enabled but FMP_API_KEY is not configured."
        )

    return settings
