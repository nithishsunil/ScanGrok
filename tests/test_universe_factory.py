"""Tests for the DataHub/iShares universe factory."""

from pathlib import Path
from typing import Any

from scangrok.data.universe_factory import create_universe_service


class FakeResponse:
    def __init__(self, text: str) -> None:
        self.text = text

    def raise_for_status(self) -> None:
        return None


class FakeSession:
    def __init__(self, payloads: dict[str, str]) -> None:
        self.payloads = payloads
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def get(self, url: str, **kwargs: Any) -> FakeResponse:
        self.calls.append((url, kwargs))
        return FakeResponse(self.payloads[url])


DATAHUB = "Symbol,Security\nAAPL,Apple\nMSFT,Microsoft\nNVDA,Nvidia\n"
IWB = (
    "iShares Russell 1000 ETF\n"
    "Ticker,Name,Asset Class,Weight\n"
    "AAPL,Apple,Equity,1\n"
    "MSFT,Microsoft,Equity,1\n"
    "NVDA,Nvidia,Equity,1\n"
    "AMZN,Amazon,Equity,1\n"
    "BIL,Cash,Cash,1\n"
)
IWR = (
    "iShares Russell Mid-Cap ETF\n"
    "Ticker,Name,Asset Class,Weight\n"
    "NVDA,Nvidia,Equity,1\n"
    "AMZN,Amazon,Equity,1\n"
    "MID1,Mid cap,Equity,1\n"
    "CASH,Cash,Cash,1\n"
)


def write_config(
    tmp_path: Path,
    active_lists: str,
    *,
    include_iwb: bool = True,
    include_iwr: bool = True,
) -> tuple[Path, Path, dict[str, str]]:
    datahub_url = "https://datahub.test/sp500.csv"
    iwb_url = "https://ishares.test/iwb.csv"
    iwr_url = "https://ishares.test/iwr.csv"
    settings_path = tmp_path / "settings.yaml"
    env_path = tmp_path / ".env"
    iwb_setting = f'      iwb_url: "{iwb_url}"' if include_iwb else ""
    iwr_setting = f'      iwr_url: "{iwr_url}"' if include_iwr else ""
    settings_path.write_text(
        f"""
universe:
  cache:
    enabled: false
    ttl_hours: 24
  active_lists:
{active_lists}
  max_tickers: 0
  exclude_symbols: []
  custom_symbols:
    - TSLA
  providers:
    datahub:
      enabled: true
      sp500_url: "{datahub_url}"
      symbol_column: Symbol
    ishares:
      enabled: true
{iwb_setting}
{iwr_setting}
""".strip(),
        encoding="utf-8",
    )
    env_path.write_text("", encoding="utf-8")
    payloads = {datahub_url: DATAHUB, iwb_url: IWB, iwr_url: IWR}
    return settings_path, env_path, payloads


def test_factory_builds_sp500_and_custom_without_fmp(tmp_path):
    settings_path, env_path, payloads = write_config(
        tmp_path, "    - sp500\n    - custom"
    )
    session = FakeSession(payloads)
    service = create_universe_service(settings_path, env_path, session)

    assert service.cache_enabled is False
    assert service.manager.sources["sp500"]
    assert session.calls == []

    result = service.get_snapshot()
    assert result.snapshot.symbols == ("AAPL", "MSFT", "NVDA", "TSLA")
    assert len(session.calls) == 1
    assert session.calls[0][0] == "https://datahub.test/sp500.csv"


def test_russell_ex_sp500_uses_iwb_minus_sp500(tmp_path):
    settings_path, env_path, payloads = write_config(
        tmp_path, "    - sp500\n    - russell1000_ex_sp500"
    )
    session = FakeSession(payloads)
    service = create_universe_service(settings_path, env_path, session)

    result = service.get_snapshot()
    assert result.snapshot.symbols == ("AAPL", "MSFT", "NVDA", "AMZN")
    assert result.snapshot.memberships["AMZN"] == ("russell1000_ex_sp500",)
    assert len(session.calls) == 2


def test_midcap_is_separate_and_removed_from_russell_bucket(tmp_path):
    settings_path, env_path, payloads = write_config(
        tmp_path,
        "    - sp500\n    - russell1000_ex_sp500\n    - midcap",
    )
    session = FakeSession(payloads)
    service = create_universe_service(settings_path, env_path, session)

    result = service.get_snapshot()
    assert result.snapshot.memberships["MID1"] == ("midcap",)
    assert result.snapshot.memberships["NVDA"] == ("sp500",)
    assert result.snapshot.memberships["AMZN"] == ("midcap",)
    assert "AMZN" not in result.snapshot.memberships.get(
        "russell1000_ex_sp500", ()
    )
    assert result.snapshot.memberships["AAPL"] == ("sp500",)
    assert len(session.calls) == 3


def test_custom_symbols_overlap_without_duplicate_scan(tmp_path):
    settings_path, env_path, payloads = write_config(
        tmp_path, "    - sp500\n    - custom"
    )

    # Explicitly make NVDA a custom symbol as well as an S&P 500 member.
    settings = settings_path.read_text(encoding="utf-8")
    settings = settings.replace(
        "  custom_symbols:\n    - TSLA",
        "  custom_symbols:\n    - NVDA\n    - TSLA",
    )
    settings_path.write_text(settings, encoding="utf-8")

    service = create_universe_service(
        settings_path,
        env_path,
        FakeSession(payloads),
    )

    result = service.get_snapshot()

    assert result.snapshot.symbols.count("NVDA") == 1
    assert result.snapshot.memberships["NVDA"] == ("sp500", "custom")
    assert "TSLA" in result.snapshot.symbols


def test_shared_provider_cache_resets_for_each_refresh(tmp_path):
    settings_path, env_path, payloads = write_config(
        tmp_path, "    - sp500\n    - russell1000_ex_sp500"
    )
    session = FakeSession(payloads)
    service = create_universe_service(settings_path, env_path, session)

    service.manager.build()
    service.manager.build()

    assert len(session.calls) == 4
