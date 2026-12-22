
"""Tests for configuration-driven universe factory."""

import json
from pathlib import Path
from typing import Any

import pytest

from scangrok.data.universe_factory import create_universe_service
from scangrok.data.universe_service import UniverseService


class FakeResponse:
    def __init__(self, payload: Any) -> None:
        self.payload = payload
        self.text = json.dumps(payload)

    def raise_for_status(self) -> None:
        return None

    def json(self) -> Any:
        return self.payload


class FakeSession:
    def __init__(self, payload: Any = None) -> None:
        self.payload = payload or [
            {"symbol": "AAPL"},
            {"symbol": "MSFT"},
        ]
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def get(self, url: str, **kwargs: Any) -> FakeResponse:
        self.calls.append((url, kwargs))
        return FakeResponse(self.payload)


@pytest.fixture
def config_files(tmp_path: Path) -> tuple[Path, Path]:
    settings_path = tmp_path / "settings.yaml"
    env_path = tmp_path / ".env"

    settings_path.write_text(
        """
universe:
  cache:
    enabled: true
    directory: CACHE_DIRECTORY
    ttl_hours: 24
  active_lists:
    - sp500
    - custom
  max_tickers: 0
  exclude_symbols: []
  custom_symbols:
    - NVDA
  providers:
    fmp:
      enabled: true
      timeout_seconds: 15
      lists:
        sp500:
          endpoint: sp500-constituent
          symbol_field: symbol
          source_name: FMP S&P 500
        nasdaq:
          endpoint: nasdaq-constituent
          symbol_field: symbol
          source_name: FMP Nasdaq
    yahoo:
      enabled: false
""".replace("CACHE_DIRECTORY", str(tmp_path / "cache")).strip(),
        encoding="utf-8",
    )

    env_path.write_text(
        "FMP_API_KEY=test-key\n",
        encoding="utf-8",
    )

    return settings_path, env_path


def test_factory_builds_service(config_files):
    settings_path, env_path = config_files
    session = FakeSession()

    service = create_universe_service(
        settings_path=settings_path,
        env_path=env_path,
        session=session,
    )

    assert isinstance(service, UniverseService)
    assert service.cache_enabled is True
    assert service.cache is not None
    assert service.cache.ttl_seconds == 24 * 3600
    assert "sp500" in service.manager.sources
    assert session.calls == []


def test_factory_uses_active_lists_only(config_files):
    settings_path, env_path = config_files
    session = FakeSession()

    service = create_universe_service(
        settings_path=settings_path,
        env_path=env_path,
        session=session,
    )

    result = service.get_snapshot()

    assert result.snapshot.symbols == ("AAPL", "MSFT", "NVDA")
    assert len(session.calls) == 1
    assert "sp500-constituent" in session.calls[0][0]


def test_factory_rejects_missing_active_provider(tmp_path):
    settings_path = tmp_path / "settings.yaml"
    env_path = tmp_path / ".env"

    settings_path.write_text(
        """
universe:
  cache:
    enabled: false
    ttl_hours: 24
  active_lists:
    - sp500
  custom_symbols: []
  exclude_symbols: []
  max_tickers: 0
  providers:
    fmp:
      enabled: false
    yahoo:
      enabled: false
""",
        encoding="utf-8",
    )
    env_path.write_text("", encoding="utf-8")

    with pytest.raises(ValueError, match="enabled provider"):
        create_universe_service(settings_path, env_path)


def test_factory_rejects_unconfigured_active_list(config_files):
    settings_path, env_path = config_files
    contents = settings_path.read_text(encoding="utf-8")
    contents = contents.replace(
        "    - sp500\n    - custom",
        "    - nasdaq100\n    - custom",
    )
    settings_path.write_text(contents, encoding="utf-8")

    with pytest.raises(ValueError, match="No FMP configuration"):
        create_universe_service(settings_path, env_path)


def test_factory_supports_disabled_cache(config_files):
    settings_path, env_path = config_files
    contents = settings_path.read_text(encoding="utf-8")
    contents = contents.replace("    enabled: true", "    enabled: false", 1)
    settings_path.write_text(contents, encoding="utf-8")

    service = create_universe_service(settings_path, env_path)

    assert service.cache_enabled is False
    assert service.cache is None


def test_factory_uses_custom_symbols_without_external_provider(tmp_path):
    settings_path = tmp_path / "settings.yaml"
    env_path = tmp_path / ".env"

    settings_path.write_text(
        """
universe:
  cache:
    enabled: false
    ttl_hours: 24
  active_lists:
    - custom
  custom_symbols:
    - AAPL
    - NVDA
  exclude_symbols: []
  max_tickers: 0
  providers:
    fmp:
      enabled: false
    yahoo:
      enabled: false
""",
        encoding="utf-8",
    )
    env_path.write_text("", encoding="utf-8")

    service = create_universe_service(settings_path, env_path)
    result = service.get_snapshot()

    assert result.snapshot.symbols == ("AAPL", "NVDA")
    assert result.origin == "refresh"
