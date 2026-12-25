"""Application orchestration for a complete ScanGrok technical scan."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from scangrok.data.config_loader import load_settings
from scangrok.data.universe_factory import create_universe_service
from scangrok.intelligence.llm_client import GeminiLLMClient
from scangrok.intelligence.shadow_evaluation import (
    GeminiShadowEvaluator,
    ShadowEvaluation,
    ShadowEvaluationService,
    append_shadow_evaluation,
)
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


def _run_shadow_evaluation(
    report: dict[str, Any],
    settings: dict[str, Any],
    *,
    evaluator: Any | None,
    output_path: str | Path,
    warnings: list[str],
) -> tuple[ShadowEvaluation, ...]:
    """Evaluate completed candidate facts as an isolated, append-only sidecar."""
    shadow_settings = settings.get("ai_shadow_evaluation", {})
    if not isinstance(shadow_settings, dict):
        raise ValueError("ai_shadow_evaluation settings must be a mapping.")
    service = ShadowEvaluationService(shadow_settings, evaluator)
    if not service.config.enabled:
        report["ai_shadow_evaluation"] = {
            "enabled": False,
            "records": [],
            "summary": {"evaluated": 0, "insufficient_evidence": 0},
        }
        return ()

    selected_evaluator = evaluator
    if selected_evaluator is None:
        try:
            selected_evaluator = GeminiShadowEvaluator(
                GeminiLLMClient.from_settings(settings),
                tier="fast",
            )
            service = ShadowEvaluationService(shadow_settings, selected_evaluator)
        except (ImportError, OSError, RuntimeError, TypeError, ValueError) as exc:
            warnings.append(
                "AI shadow evaluator unavailable; candidates will be recorded "
                f"as INSUFFICIENT_EVIDENCE: {type(exc).__name__}: {exc}"
            )

    records: list[ShadowEvaluation] = []
    for item in report.get("setups", []):
        technical = item.get("technical") or {}
        quantitative = item.get("quantitative") or {}
        policy = item.get("strategy_policy") or {}
        if technical.get("status") != "QUALIFIED":
            continue

        policy_status = policy.get("status")
        evidence_sufficient = (
            quantitative.get("complete") is True
            and isinstance(policy_status, str)
            and bool(policy_status.strip())
        )
        candidate = {
            "ticker": technical.get("ticker"),
            "style": technical.get("style"),
            "timeframe": technical.get("timeframe"),
            "direction": technical.get("direction"),
            "technical_status": technical.get("status"),
            "technical_reason": technical.get("reason"),
            "indicators": {
                "rsi": technical.get("rsi"),
                "k": technical.get("k"),
                "d": technical.get("d"),
                "j": technical.get("j"),
                "crossover_recent": technical.get("crossover_recent"),
                "bars": technical.get("bars"),
            },
            "quantitative": quantitative,
            "quant_diagnostics": item.get("quant_diagnostics") or {},
            "strategy_policy": policy,
            "options_data_status": "NOT_INTEGRATED",
        }
        record = service.evaluate(
            candidate_id=str(item.get("id") or ""),
            rule_based_decision=str(item.get("eligibility") or "UNCLASSIFIED"),
            candidate=candidate,
            evidence_sufficient=evidence_sufficient,
        )
        if record is not None:
            records.append(record)

    destination = Path(output_path)
    try:
        for record in records:
            append_shadow_evaluation(destination, record)
    except OSError as exc:
        warnings.append(
            "AI shadow sidecar could not be written; scan decisions are unchanged: "
            f"{type(exc).__name__}: {exc}"
        )

    insufficient = sum(
        record.decision == "INSUFFICIENT_EVIDENCE" for record in records
    )
    report["ai_shadow_evaluation"] = {
        "enabled": True,
        "records": [record.to_dict() for record in records],
        "summary": {
            "evaluated": len(records),
            "insufficient_evidence": insufficient,
            "approve": sum(record.decision == "APPROVE" for record in records),
            "reject": sum(record.decision == "REJECT" for record in records),
        },
        "sidecar_path": str(destination),
        "affects_scanner_decision": False,
        "can_authorize_order": False,
    }
    return tuple(records)


def run_scan(
    *,
    settings_path: str | Path = "config/settings.yaml",
    env_path: str | Path = ".env",
    output_dir: str | Path = "output/reports",
    formats: Sequence[str] = ("json", "csv", "html"),
    tickers: Sequence[str] | None = None,
    max_tickers: int | None = None,
    ohlc_provider: YahooOHLCProvider | None = None,
    shadow_evaluator: Any | None = None,
    shadow_output_path: str | Path | None = None,
) -> ScanRunResult:
    """Load the universe, fetch Yahoo OHLC, scan, score, and write reports.

    Quant scoring is an independent enrichment. Missing inputs never change
    technical qualification and remain explicitly unscored. Optional AI shadow
    evaluation runs after deterministic decisions and writes only a sidecar.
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

    sidecar = shadow_output_path or (
        Path(output_dir).parent / "ai-shadow" / "evaluations.jsonl"
    )
    _run_shadow_evaluation(
        report,
        settings,
        evaluator=shadow_evaluator,
        output_path=sidecar,
        warnings=warnings,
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
