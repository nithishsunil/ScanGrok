"""Application orchestration for a complete ScanGrok technical scan."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from scangrok.data.config_loader import load_settings
from scangrok.data.universe_factory import create_universe_service
from scangrok.market.yahoo_ohlc_provider import YahooOHLCProvider
from scangrok.reporting.report_builder import build_scan_report, write_scan_report
from scangrok.scanner.multi_ticker_engine import ScanBatch, scan_watchlist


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
    """Load the universe, fetch Yahoo OHLC, scan, and write reports.

    Report rendering/writing errors are captured in warnings and never replace
    or mutate the deterministic ScanBatch result.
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
    batch = scan_watchlist(watchlist)
    combined_errors = dict(data_errors)
    combined_errors.update(batch.errors)
    batch = ScanBatch(
        results=batch.results,
        errors=combined_errors,
        tickers_submitted=len(selected_tickers),
        tickers_scanned=len(watchlist) - len(batch.errors),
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
    }
    report = build_scan_report(
        batch,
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
