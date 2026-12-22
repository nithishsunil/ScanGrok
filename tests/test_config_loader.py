
"""Tests for ScanGrok configuration loading."""

from pathlib import Path

import pytest

from scangrok.data.config_loader import (
    ConfigurationError,
    load_settings,
)

VALID_SETTINGS = """
app:
  name: ScanGrok

universe:
  active_lists:
    - sp500
    - custom
  cache:
    enabled: true
    directory: output/cache/universe
    ttl_hours: 24
  providers:
    fmp:
      enabled: true
    yahoo:
      enabled: false
"""


def write_settings(tmp_path: Path, content: str) -> Path:
    path = tmp_path / "settings.yaml"
    path.write_text(content, encoding="utf-8")
    return path


def test_loads_valid_settings_and_credentials(tmp_path, monkeypatch):
    settings_file = write_settings(tmp_path, VALID_SETTINGS)
    env_file = tmp_path / ".env"

    monkeypatch.setenv("FMP_API_KEY", "test-fmp-key")
    monkeypatch.setenv("PUBLIC_ACCOUNT_NUMBER", "test-account")
    monkeypatch.setenv("PUBLIC_SECRET_KEY", "test-secret")

    settings = load_settings(settings_file, env_file)

    assert settings["app"]["name"] == "ScanGrok"
    assert settings["credentials"]["fmp_api_key"] == "test-fmp-key"
    assert (
        settings["credentials"]["public_account_number"]
        == "test-account"
    )
    assert settings["credentials"]["public_secret_key"] == "test-secret"


def test_missing_settings_file_rejected(tmp_path):
    with pytest.raises(ConfigurationError, match="does not exist"):
        load_settings(tmp_path / "missing.yaml", tmp_path / ".env")


def test_empty_settings_rejected(tmp_path):
    settings_file = write_settings(tmp_path, "")
    with pytest.raises(ConfigurationError, match="YAML mapping"):
        load_settings(settings_file, tmp_path / ".env")


def test_invalid_yaml_rejected(tmp_path):
    settings_file = write_settings(tmp_path, "universe: [")
    with pytest.raises(ConfigurationError, match="Invalid YAML"):
        load_settings(settings_file, tmp_path / ".env")


def test_missing_universe_rejected(tmp_path):
    settings_file = write_settings(tmp_path, "app:\n  name: ScanGrok\n")
    with pytest.raises(ConfigurationError, match="universe"):
        load_settings(settings_file, tmp_path / ".env")


def test_empty_active_lists_rejected(tmp_path):
    content = VALID_SETTINGS.replace(
        "    - sp500\n    - custom\n",
        "  active_lists: []\n",
    )
    settings_file = write_settings(tmp_path, content)

    with pytest.raises(ConfigurationError, match="active_lists"):
        load_settings(settings_file, tmp_path / ".env")


def test_duplicate_active_lists_rejected(tmp_path):
    content = VALID_SETTINGS.replace(
        "    - custom\n",
        "    - sp500\n",
    )
    settings_file = write_settings(tmp_path, content)

    with pytest.raises(ConfigurationError, match="Duplicate"):
        load_settings(settings_file, tmp_path / ".env")


def test_invalid_cache_ttl_rejected(tmp_path):
    content = VALID_SETTINGS.replace("ttl_hours: 24", "ttl_hours: 0")
    settings_file = write_settings(tmp_path, content)

    with pytest.raises(ConfigurationError, match="ttl_hours"):
        load_settings(settings_file, tmp_path / ".env")


def test_missing_fmp_key_rejected_when_enabled(
    tmp_path, monkeypatch
):
    settings_file = write_settings(tmp_path, VALID_SETTINGS)
    monkeypatch.delenv("FMP_API_KEY", raising=False)

    with pytest.raises(ConfigurationError, match="FMP_API_KEY"):
        load_settings(settings_file, tmp_path / ".env")


def test_fmp_key_not_required_when_disabled(tmp_path, monkeypatch):
    content = VALID_SETTINGS.replace(
        "    fmp:\n      enabled: true",
        "    fmp:\n      enabled: false",
    )
    settings_file = write_settings(tmp_path, content)
    monkeypatch.delenv("FMP_API_KEY", raising=False)

    settings = load_settings(settings_file, tmp_path / ".env")

    assert settings["credentials"]["fmp_api_key"] == ""


def test_invalid_provider_configuration_rejected(tmp_path):
    content = VALID_SETTINGS.replace(
        "      enabled: true",
        "      enabled: yes",
        1,
    ).replace("enabled: yes", "enabled: maybe")
    settings_file = write_settings(tmp_path, content)

    with pytest.raises(ConfigurationError, match="enabled"):
        load_settings(settings_file, tmp_path / ".env")
