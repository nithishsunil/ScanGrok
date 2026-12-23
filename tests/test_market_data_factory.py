"""Tests for settings-driven market-data provider construction."""

import pytest

from scangrok.market.market_data_factory import build_market_data_provider


class StubPublicClient:
    pass


class StubYahooProvider:
    pass


def test_factory_builds_provider_chain_with_injected_dependencies():
    chain = build_market_data_provider(
        {
            "market_data": {
                "max_quote_age_seconds": 180,
                "providers": {
                    "public": {"enabled": True},
                    "yahoo": {"enabled": True},
                },
            }
        },
        public_client=StubPublicClient(),
        yahoo_provider=StubYahooProvider(),
    )

    assert chain._max_quote_age_seconds == 180
    assert chain._primary._client.__class__ is StubPublicClient
    assert chain._fallback.__class__ is StubYahooProvider


def test_factory_requires_public_secret_when_client_not_injected():
    with pytest.raises(ValueError, match="PUBLIC_SECRET_KEY"):
        build_market_data_provider(
            {
                "market_data": {
                    "providers": {
                        "public": {"enabled": True},
                        "yahoo": {"enabled": True},
                    }
                },
                "credentials": {},
            }
        )


def test_factory_rejects_disabled_fallback():
    with pytest.raises(ValueError, match="Yahoo fallback provider is disabled"):
        build_market_data_provider(
            {
                "market_data": {
                    "providers": {
                        "public": {"enabled": True},
                        "yahoo": {"enabled": False},
                    }
                }
            },
            public_client=StubPublicClient(),
        )
