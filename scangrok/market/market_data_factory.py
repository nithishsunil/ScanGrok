"""Build the configured market-data provider chain from ScanGrok settings."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from scangrok.brokerage.public_provider import PublicApiClient
from scangrok.market.provider_chain import FallbackMarketDataProvider
from scangrok.market.public_provider import PublicMarketDataProvider
from scangrok.market.yahoo_provider import YahooFinanceMarketDataProvider


def build_market_data_provider(
    settings: Mapping[str, Any],
    *,
    public_client: PublicApiClient | None = None,
    yahoo_provider: YahooFinanceMarketDataProvider | None = None,
) -> FallbackMarketDataProvider:
    """Create Public-primary/Yahoo-fallback routing from loaded settings.

    Injected clients/providers keep tests offline and allow callers to manage
    PublicApiClient lifecycle explicitly.
    """

    if not isinstance(settings, Mapping):
        raise TypeError("settings must be a mapping.")

    market_data = settings.get("market_data", {})
    if not isinstance(market_data, Mapping):
        raise ValueError("market_data settings must be a mapping.")

    providers = market_data.get("providers", {})
    if not isinstance(providers, Mapping):
        raise ValueError("market_data.providers must be a mapping.")

    public_config = providers.get("public", {})
    yahoo_config = providers.get("yahoo", {})
    if not isinstance(public_config, Mapping) or not isinstance(yahoo_config, Mapping):
        raise ValueError("Public and Yahoo provider settings must be mappings.")
    if not public_config.get("enabled", True):
        raise ValueError("Public primary provider is disabled in configuration.")
    if not yahoo_config.get("enabled", True):
        raise ValueError("Yahoo fallback provider is disabled in configuration.")

    if public_client is None:
        credentials = settings.get("credentials", {})
        if not isinstance(credentials, Mapping):
            raise ValueError("Loaded credentials must be a mapping.")
        secret_key = credentials.get("public_secret_key", "")
        account_number = credentials.get("public_account_number", "") or None
        if not isinstance(secret_key, str) or not secret_key.strip():
            raise ValueError(
                "PUBLIC_SECRET_KEY is required to initialize the Public market-data provider."
            )
        public_client = PublicApiClient(
            secret_key=secret_key,
            account_number=account_number,
            timeout_seconds=float(public_config.get("timeout_seconds", 20)),
        )

    if yahoo_provider is None:
        yahoo_provider = YahooFinanceMarketDataProvider(
            batch_size=int(yahoo_config.get("batch_size", 100))
        )

    return FallbackMarketDataProvider(
        primary=PublicMarketDataProvider(public_client),
        fallback=yahoo_provider,
        max_quote_age_seconds=float(
            market_data.get("max_quote_age_seconds", 300)
        ),
    )
