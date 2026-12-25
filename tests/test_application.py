from pathlib import Path

import pandas as pd

from scangrok.application import run_scan
from scangrok.market.yahoo_ohlc_provider import YahooOHLCProvider


def candles(periods: int = 100) -> pd.DataFrame:
    index = pd.date_range("2026-01-01", periods=periods, freq="D")
    close = pd.Series(range(100, 100 + periods), index=index, dtype=float)
    return pd.DataFrame(
        {"High": close + 1, "Low": close - 1, "Close": close, "Volume": 1000},
        index=index,
    )


def write_settings(tmp_path: Path) -> Path:
    settings = tmp_path / "settings.yaml"
    settings.write_text(
        """
universe:
  active_lists: [custom]
  custom_symbols: [AAPL]
  exclude_symbols: []
  max_tickers: 0
  cache:
    enabled: false
    ttl_hours: 24
  providers: {}
""".strip(),
        encoding="utf-8",
    )
    return settings


def test_yahoo_ohlc_provider_requests_5m_and_daily_frames():
    calls = []

    def fetcher(ticker, *, period, interval):
        calls.append((ticker, period, interval))
        return candles()

    provider = YahooOHLCProvider(history_fetcher=fetcher)
    frames = provider.fetch_ticker("aapl")

    assert list(frames) == ["short_term", "swing"]
    assert len(frames["short_term"]) == 100
    assert len(frames["swing"]) == 100
    assert calls == [
        ("AAPL", "60d", "5m"),
        ("AAPL", "2y", "1d"),
    ]


def test_yahoo_ohlc_provider_isolates_symbol_errors():
    def fetcher(ticker, *, period, interval):
        if ticker == "BAD":
            return pd.DataFrame()
        return candles()

    provider = YahooOHLCProvider(history_fetcher=fetcher)
    watchlist, errors = provider.fetch_watchlist(["AAPL", "BAD"])

    assert set(watchlist) == {"AAPL"}
    assert "BAD" in errors


def test_run_scan_writes_reports_for_explicit_tickers(tmp_path: Path):
    def fetcher(ticker, *, period, interval):
        return candles()

    result = run_scan(
        settings_path=write_settings(tmp_path),
        env_path=tmp_path / ".env",
        output_dir=tmp_path / "reports",
        tickers=["AAPL"],
        ohlc_provider=YahooOHLCProvider(history_fetcher=fetcher),
    )

    assert result.batch.tickers_submitted == 1
    assert result.batch.tickers_scanned == 1
    assert set(result.report_paths) == {"json", "csv", "html"}
    assert all(path.is_file() for path in result.report_paths.values())
    assert result.report["provider_provenance"]["ohlc"]["provider"] == "yahoo_finance"
    assert len(result.report["setups"]) == 4
    assert all(item["quantitative"] is not None for item in result.report["setups"])
    assert result.report["summary"]["quant_scored"] == 2
    assert result.report["summary"]["quant_incomplete"] == 2
    assert all(item["strategy_policy"]["spy_regime"]["regime"] == "BULLISH" for item in result.report["setups"])
    assert all(item["strategy_policy"]["stock_regime"]["regime"] == "BULLISH" for item in result.report["setups"])


def test_report_failure_does_not_discard_scan_results(tmp_path: Path):
    def fetcher(ticker, *, period, interval):
        return candles()

    result = run_scan(
        settings_path=write_settings(tmp_path),
        env_path=tmp_path / ".env",
        output_dir=tmp_path / "reports",
        formats=("unsupported",),
        tickers=["AAPL"],
        ohlc_provider=YahooOHLCProvider(history_fetcher=fetcher),
    )

    assert result.batch.tickers_scanned == 1
    assert result.report_paths == {}
    assert any("Report generation failed" in item for item in result.warnings)
