"""Application orchestration for a complete ScanGrok technical scan."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from scangrok.data.config_loader import load_settings
from scangrok.data.universe_factory import create_universe_service
from scangrok.market.yahoo_ohlc_provider import YahooOHLCProvider
from scangrok.reporting.report_builder import build_scan_report, write_scan_report
from scangrok.scanner.multi_ticker_engine import ScanBatch, scan_watchlist
from scangrok.scanner.quant_engine import score_scan_setups
from scangrok.scanner.dual_style_engine import TradeStyle


@dataclass(frozen=True)
class ScanRunResult:
    """Scan output plus report status and operational diagnostics."""

    batch: ScanBatch
    report: dict[str, Any]
    report_paths: dict[str, Path]
    data_errors: dict[str, str]
    warnings: tuple[str, ...]


def run_scan(
    *,
    settings_path: str | Path = "config/settings.yaml",
    env_path: str | Path = ".env",
    output_dir: str | Path = "output/reports",
    formats: Sequence[str] = ("json", "csv", "html"),
    tickers: Sequence[str] | None = None,
    max_tickers: int | None = None,
    ohlc_provider: YahooOHLCProvider | None = None,
) -> ScanRunResult:
    """Load the universe, fetch Yahoo OHLC, scan, score, and write reports.

    Quant scoring is an independent enrichment. Missing inputs never change
    technical qualification and remain explicitly unscored.
    """
    settings = load_settings(settings_path=settings_path, env_path=env_path)
    warnings: list[str] = []
    universe_origin = "explicit_tickers"
    universe_stale = False
    universe_sources: dict[str, str] = {}

    if tickers is None:
        service = create_universe_service(
            settings_path=settings_path,
            env_path=env_path,
        )
        universe_result = service.get_snapshot()
        selected_tickers = list(universe_result.snapshot.symbols)
        universe_origin = universe_result.origin
        universe_stale = universe_result.stale
        universe_sources = dict(universe_result.snapshot.sources)
        warnings.extend(universe_result.warnings)
        if universe_result.errors:
            warnings.append(
                "Universe refresh diagnostics: "
                + "; ".join(
                    f"{key}: {value}"
                    for key, value in universe_result.errors.items()
                )
            )
    else:
        selected_tickers = list(tickers)

    if max_tickers is not None:
        if isinstance(max_tickers, bool) or max_tickers < 1:
            raise ValueError("max_tickers must be a positive integer.")
        selected_tickers = selected_tickers[:max_tickers]

    provider = ohlc_provider or YahooOHLCProvider()
    watchlist, data_errors = provider.fetch_watchlist(selected_tickers)

    benchmark_frames = None
    benchmark_error = None
    spy_daily_data = None
    try:
        benchmark_data = provider.fetch_ticker("SPY")
        spy_daily_data = benchmark_data["swing"]
        benchmark_frames = {
            TradeStyle.SHORT_TERM: benchmark_data["short_term"],
            TradeStyle.SWING: benchmark_data["swing"],
        }
    except Exception as exc:  # noqa: BLE001 - fail-closed regime policy and RS
        benchmark_error = f"{type(exc).__name__}: {exc}"
        warnings.append(f"SPY benchmark unavailable; strategy policy and relative strength fail closed: {benchmark_error}")

    vix_daily_data = None
    try:
        vix_daily_data = provider.fetch_daily("^VIX")
    except Exception as exc:  # noqa: BLE001 - volatility context is explicitly pending
        warnings.append(
            f"VIX benchmark unavailable; volatility-sensitive strategies remain pending: "
            f"{type(exc).__name__}: {exc}"
        )

    strategy_settings = settings.get("strategy_policy", {})
    if not isinstance(strategy_settings, dict):
        raise ValueError("strategy_policy settings must be a mapping.")
    batch = scan_watchlist(
        watchlist,
        spy_daily_data=spy_daily_data,
        vix_daily_data=vix_daily_data,
        strategy_policy_settings=strategy_settings,
    )
    combined_errors = dict(data_errors)
    combined_errors.update(batch.errors)
    batch = ScanBatch(
        results=batch.results,
        errors=combined_errors,
        tickers_submitted=len(selected_tickers),
        tickers_scanned=len(watchlist) - len(batch.errors),
    )

    quant_scores = score_scan_setups(
        batch.results,
        watchlist,
        benchmark_frames,
        now=datetime.now(UTC),
    )

    provenance = {
        "universe": {
            "origin": universe_origin,
            "stale": universe_stale,
            "sources": universe_sources,
        },
        "ohlc": {
            "provider": provider.provider_name,
            "short_term_interval": "5m",
            "swing_interval": "1d",
        },
        "quant": {
            "benchmark": "SPY",
            "volatility_benchmark": "VIX",
            "benchmark_provider": provider.provider_name if benchmark_frames else None,
            "benchmark_error": benchmark_error,
            "weights": {
                "relative_strength": 30.0,
                "setup_quality": 25.0,
                "trend_strength": 20.0,
                "relative_volume": 15.0,
                "liquidity": 10.0,
            },
        },
    }
    report = build_scan_report(
        batch,
        quant_scores=quant_scores,
        provider_provenance=provenance,
    )

    report_paths: dict[str, Path] = {}
    try:
        report_paths = write_scan_report(
            report,
            output_dir,
            formats=formats,
        )
    except (OSError, ValueError, TypeError) as exc:
        warnings.append(
            f"Report generation failed; scan results remain available: "
            f"{type(exc).__name__}: {exc}"
        )

    return ScanRunResult(
        batch=batch,
        report=report,
        report_paths=report_paths,
        data_errors=data_errors,
        warnings=tuple(warnings),
    )
