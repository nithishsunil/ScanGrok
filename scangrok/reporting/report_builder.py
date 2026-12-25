"""Build portable JSON, CSV and HTML reports from ScanGrok scan results."""

from __future__ import annotations

import csv
import html
import io
import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, is_dataclass
from datetime import UTC, date, datetime
from decimal import Decimal
from enum import Enum
from math import isfinite
from pathlib import Path
from typing import Any

import numpy as np

from scangrok.intelligence.market_analyst import AIAnalysis
from scangrok.options.strategy_selector import (
    OptionStrategyResult,
    QualifiedOptionsBatch,
)
from scangrok.scanner.multi_ticker_engine import ScanBatch
from scangrok.scanner.scoring import ScoreResult, rank_candidates

REPORT_VERSION = "16.11"
CSV_FIELDS = (
    "ticker", "style", "timeframe", "direction", "status", "rsi", "k", "d",
    "j", "crossover_recent", "technical_reason", "eligibility",
    "directional_conflict", "quant_score", "quant_classification",
    "quant_complete", "quant_missing_factors", "quant_reasons",
    "quant_contribution_relative_strength", "quant_contribution_setup_quality",
    "quant_contribution_trend_strength", "quant_contribution_relative_volume",
    "quant_contribution_liquidity",
    "quant_relative_strength", "quant_setup_quality", "quant_trend_strength",
    "quant_relative_volume", "quant_liquidity", "ai_score", "ai_confidence", "ai_veto",
    "ai_summary", "option_type", "expiration_date", "long_contract",
    "long_strike", "long_ask", "short_contract", "short_strike", "short_bid",
    "net_debit", "max_loss", "max_profit", "reward_risk_ratio",
    "options_reason", "trade_plan_status", "stock_reference_price", "stock_entry_trigger", "stock_stop_loss", "stock_target", "stock_support", "stock_resistance", "stock_atr", "trade_plan_strategy", "trade_plan_expiration", "trade_plan_max_loss", "trade_plan_max_profit", "trade_plan_risk_reward", "ai_reason", "spy_regime", "stock_regime",
    "combined_regime", "allowed_strategies", "blocked_strategies",
    "selector_supported_strategies", "pending_engine_strategies", "strategy_policy_status", "strategy_policy_reason",
)


def setup_report_key(setup: Any) -> str:
    """Return the stable identifier used to attach optional enrichments."""
    return f"{setup.ticker}_{setup.style.value}_{setup.direction.value}"


def _json_value(value: Any) -> Any:
    """Convert supported domain values into strict JSON-safe primitives."""
    if isinstance(value, np.generic):
        return _json_value(value.item())
    if value is None or isinstance(value, (str, int, bool)):
        return value
    if isinstance(value, float):
        return value if isfinite(value) else None
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, Enum):
        return value.value
    if is_dataclass(value) and not isinstance(value, type):
        return _json_value(asdict(value))
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list, set)):
        return [_json_value(item) for item in value]
    raise TypeError(f"Unsupported report value: {type(value).__name__}")


def _option_summary(result: OptionStrategyResult | None) -> dict[str, Any] | None:
    if result is None:
        return None
    selected = result.selected_spread
    return {
        "expiration_date": result.expiration_date,
        "selected_spread": _json_value(selected) if selected else None,
        "best_reward_risk_ratio": _json_value(result.best_reward_risk_ratio),
        "rejected_contracts": [
            {"contract": _json_value(item.contract), "reason": item.reason}
            for item in result.rejected_contracts
        ],
        "reason": result.reason,
    }


def _quant_decision(technical_status: str, quant: Mapping[str, Any] | None) -> str:
    """Return report-only eligibility; never changes scanner or broker decisions."""
    if technical_status == "NO_SETUP":
        return "INELIGIBLE_NO_SETUP"
    if technical_status == "INSUFFICIENT_DATA":
        return "INELIGIBLE_INSUFFICIENT_DATA"
    if technical_status == "WATCHLIST":
        return "WATCHLIST"
    if technical_status != "QUALIFIED":
        return "INELIGIBLE"
    if not quant or quant.get("complete") is not True:
        return "PENDING_QUANT"
    classification = quant.get("classification")
    if classification in {"HIGH_QUALITY", "QUALIFIED"}:
        return "ACTIONABLE_CANDIDATE"
    if classification == "WATCHLIST":
        return "QUANT_WATCHLIST"
    return "REJECTED_BY_QUANT"


def _quant_diagnostics(quant: Mapping[str, Any] | None) -> dict[str, Any]:
    if not quant:
        return {"factor_contributions": {}, "reasons": ["Quant score unavailable."]}
    weights = {
        "relative_strength": 30.0,
        "setup_quality": 25.0,
        "trend_strength": 20.0,
        "relative_volume": 15.0,
        "liquidity": 10.0,
    }
    factors = quant.get("factor_scores") or {}
    contributions = {
        name: round(float(value) * weights[name] / 100.0, 2)
        for name, value in factors.items()
        if name in weights and value is not None
    }
    missing = list(quant.get("missing_factors") or [])
    reasons = []
    if quant.get("complete") is not True:
        reasons.append("Incomplete Quant inputs: " + ", ".join(missing or ["unknown factors"]) + ".")
    score = quant.get("score")
    classification = quant.get("classification")
    if classification == "REJECT":
        reasons.append(f"Quant score {score} is below the 65-point watchlist threshold.")
    elif classification == "WATCHLIST":
        reasons.append("Quant score is watchlist-level; it is not an accepted Quant candidate.")
    elif classification in {"QUALIFIED", "HIGH_QUALITY"}:
        reasons.append(f"Quant classification: {classification}.")
    for name, value in factors.items():
        if value is not None and value < 40:
            reasons.append(f"Low {name.replace('_', ' ')} factor ({value:.1f}/100).")
    if not reasons:
        reasons.append("No Quant rejection reason recorded.")
    return {"factor_contributions": contributions, "reasons": reasons}


def _directional_conflicts(setups: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    by_ticker: dict[str, dict[str, set[str]]] = {}
    for item in setups:
        technical = item.get("technical") or {}
        ticker = str(technical.get("ticker", "")).upper()
        style = str(technical.get("style", ""))
        direction = str(technical.get("direction", ""))
        status = str(technical.get("status", ""))
        if ticker and status in {"QUALIFIED", "WATCHLIST"}:
            by_ticker.setdefault(ticker, {}).setdefault(style, set()).add(direction)
    conflicts = {}
    for ticker, styles in by_ticker.items():
        short = styles.get("SHORT_TERM", set())
        swing = styles.get("SWING", set())
        if (("BULLISH" in short and "BEARISH" in swing)
                or ("BEARISH" in short and "BULLISH" in swing)):
            conflicts[ticker] = {
                "short_term": sorted(short),
                "swing": sorted(swing),
                "conflict": True,
            }
    return conflicts


def build_scan_report(
    batch: ScanBatch,
    *,
    options_batch: QualifiedOptionsBatch | None = None,
    quant_scores: Mapping[str, ScoreResult] | None = None,
    ai_analyses: Mapping[str, AIAnalysis] | None = None,
    provider_provenance: Mapping[str, Any] | None = None,
    generated_at: datetime | None = None,
) -> dict[str, Any]:
    """Create a versioned report without changing scanner decisions.

    Optional enrichment maps are keyed by `setup_report_key(setup)`.
    Missing enrichment remains null; it is never inferred or fabricated.
    """
    if not isinstance(batch, ScanBatch):
        raise TypeError("batch must be a ScanBatch.")
    if options_batch is not None and not isinstance(options_batch, QualifiedOptionsBatch):
        raise TypeError("options_batch must be a QualifiedOptionsBatch or None.")

    option_by_key = {
        setup_report_key(item.setup): item for item in options_batch.results
    } if options_batch else {}
    option_errors = dict(options_batch.errors) if options_batch else {}
    quant_scores = quant_scores or {}
    ai_analyses = ai_analyses or {}

    setups = []
    for setup in batch.results:
        key = setup_report_key(setup)
        quant = quant_scores.get(key)
        ai = ai_analyses.get(key)
        option = option_by_key.get(key)
        technical = _json_value(setup)
        quantitative = _json_value(quant) if quant is not None else None
        setups.append({
            "id": key,
            "technical": technical,
            "quantitative": quantitative,
            "eligibility": _quant_decision(technical["status"], quantitative),
            "quant_diagnostics": _quant_diagnostics(quantitative),
            "ai_assessment": _json_value(ai) if ai is not None else None,
            "options": _option_summary(option),
            "price_plan": _json_value(setup.price_plan) if setup.price_plan else None,
            "strategy_policy": _json_value(setup.strategy_policy) if setup.strategy_policy else None,
        })

    timestamp = generated_at or datetime.now(UTC)
    if timestamp.tzinfo is None:
        raise ValueError("generated_at must be timezone-aware.")

    quant_complete = sum(1 for item in setups if (item["quantitative"] or {}).get("complete") is True)
    quant_incomplete = sum(1 for item in setups if item["quantitative"] is not None and (item["quantitative"] or {}).get("complete") is False)

    conflicts = _directional_conflicts(setups)
    actionable = [
        item for item in setups
        if item["eligibility"] == "ACTIONABLE_CANDIDATE"
        and item["quantitative"] is not None
        and item["quantitative"].get("complete") is True
    ]
    watchlist_candidates = [
        item for item in setups
        if item["eligibility"] in {"WATCHLIST", "QUANT_WATCHLIST"}
        and item["quantitative"] is not None
        and item["quantitative"].get("complete") is True
    ]
    research = [
        item for item in setups
        if item["quantitative"] is not None
        and item["quantitative"].get("complete") is True
    ]

    def ranked(items: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
        result = {"bullish": [], "bearish": []}
        for item in items:
            direction = str(item["technical"]["direction"]).lower()
            if direction not in result:
                continue
            result[direction].append({
                "id": item["id"],
                "ticker": item["technical"]["ticker"],
                "style": item["technical"]["style"],
                "score": item["quantitative"]["score"],
                "classification": item["quantitative"]["classification"],
                "eligibility": item["eligibility"],
                "directional_conflict": item["technical"]["ticker"] in conflicts,
            })
        for direction_items in result.values():
            direction_items.sort(key=lambda row: (-row["score"], row["id"]))
        return result

    return {
        "report_version": REPORT_VERSION,
        "generated_at": timestamp.astimezone(UTC).isoformat(),
        "summary": {
            "tickers_submitted": batch.tickers_submitted,
            "tickers_scanned": batch.tickers_scanned,
            "setups_total": len(batch.results),
            "qualified": len(batch.qualified),
            "watchlist": len(batch.watchlist),
            "no_setup": len(batch.no_setup),
            "insufficient_data": len(batch.insufficient_data),
            "scan_errors": len(batch.errors),
            "quant_scored": quant_complete,
            "quant_incomplete": quant_incomplete,
            "options_evaluated": len(option_by_key),
            "options_errors": len(option_errors),
            "actionable_candidates": len(actionable),
            "quant_watchlist_candidates": len(watchlist_candidates),
            "directional_conflicts": len(conflicts),
            "quant_rejected": sum(
                1 for item in setups if item["eligibility"] == "REJECTED_BY_QUANT"
            ),
        },
        "setups": setups,
        "trade_plan": _build_trade_plan(setups),
        "rankings": {
            "actionable": ranked(actionable),
            "watchlist": ranked(watchlist_candidates),
            "research": ranked(research),
        },
        "directional_conflicts": conflicts,
        "quant_rankings": _json_value(rank_candidates(quant_scores)),
        "errors": {
            "scan": _json_value(batch.errors),
            "options": _json_value(option_errors),
        },
        "provider_provenance": _json_value(provider_provenance or {}),
        "score_semantics": {
            "quantitative": "Deterministic weighted score; incomplete inputs remain unscored.",
            "ai": "Qualitative advisory score from 0 to 100; not a probability of profit or win rate.",
            "eligibility": "Deterministic Python eligibility and risk rules remain authoritative.",
        },
    }



def _build_trade_plan(setups: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Build the standalone trade-plan view without inventing missing data."""
    plans = []
    for item in setups:
        technical = item.get("technical") or {}
        price = item.get("price_plan") or {}
        quant = item.get("quantitative") or {}
        ai = item.get("ai_assessment") or {}
        options = item.get("options") or {}
        policy = item.get("strategy_policy") or {}
        spread = options.get("selected_spread") or {}
        long_leg = spread.get("long_leg") or {}
        short_leg = spread.get("short_leg") or {}
        eligibility = item.get("eligibility")
        if technical.get("status") != "QUALIFIED":
            status = "NOT_TECHNICALLY_QUALIFIED"
        elif eligibility == "REJECTED_BY_QUANT":
            status = "REJECTED_BY_QUANT"
        elif eligibility != "ACTIONABLE_CANDIDATE":
            status = "PENDING_QUANT"
        elif policy.get("status") not in {"APPROVED_DIRECTIONAL", "APPROVED_NEUTRAL"}:
            status = policy.get("status") or "PENDING_MARKET_REGIME"
        elif not price:
            status = "PENDING_PRICE_LEVELS"
        elif policy.get("status") == "APPROVED_NEUTRAL":
            status = "PENDING_NEUTRAL_STRATEGY_ENGINE"
        elif not spread:
            status = "PENDING_OPTION_DATA"
        else:
            status = "WAITING_FOR_ENTRY"
        strategy = None
        if spread:
            strategy = "BULL_CALL_DEBIT_SPREAD" if technical.get("direction") == "BULLISH" else "BEAR_PUT_DEBIT_SPREAD"
        ai_reasons = []
        if ai.get("summary"):
            ai_reasons.append(ai["summary"])
        ai_reasons.extend(ai.get("positive_factors") or [])
        ai_reasons.extend(ai.get("risk_factors") or [])
        if ai.get("veto"):
            ai_reasons.append("AI advisory veto: " + str(ai.get("veto_reason") or "Human review requested."))
        plans.append({
            "id": item.get("id"), "ticker": technical.get("ticker"),
            "style": technical.get("style"), "timeframe": technical.get("timeframe"),
            "direction": technical.get("direction"), "technical_status": technical.get("status"),
            "eligibility": eligibility, "quant_score": quant.get("score"),
            "quant_classification": quant.get("classification"),
            "quant_reason": "; ".join((item.get("quant_diagnostics") or {}).get("reasons") or []),
            "technical_reason": technical.get("reason"), "ai_score": ai.get("ai_score"),
            "ai_confidence": ai.get("confidence"), "ai_reason": "; ".join(ai_reasons) if ai_reasons else None,
            "reference_price": price.get("reference_close"), "entry_trigger": price.get("entry_trigger"),
            "stop_loss": price.get("stop_loss"), "target": price.get("target"),
            "support": price.get("support_20_bar"), "resistance": price.get("resistance_20_bar"),
            "atr": price.get("atr"), "signal_bar_timestamp": price.get("signal_bar_timestamp"),
            "entry_rule": price.get("entry_rule"), "invalidation_rule": price.get("invalidation_rule"),
            "calculation_basis": price.get("calculation_basis"),
            "strategy": strategy, "expiration_date": options.get("expiration_date"),
            "option_type": spread.get("option_type"), "long_contract": long_leg.get("symbol"),
            "long_strike": long_leg.get("strike"), "short_contract": short_leg.get("symbol"),
            "short_strike": short_leg.get("strike"), "net_debit": spread.get("net_debit"),
            "max_loss": spread.get("max_loss"), "max_profit": spread.get("max_profit"),
            "reward_risk_ratio": spread.get("reward_risk_ratio"),
            "options_reason": options.get("reason"),
            "spy_regime": (policy.get("spy_regime") or {}).get("regime"),
            "spy_regime_reason": (policy.get("spy_regime") or {}).get("reason"),
            "stock_regime": (policy.get("stock_regime") or {}).get("regime"),
            "stock_regime_reason": (policy.get("stock_regime") or {}).get("reason"),
            "combined_regime": policy.get("combined_regime"),
            "allowed_strategies": policy.get("allowed_strategies") or [],
            "blocked_strategies": policy.get("blocked_strategies") or [],
            "selector_supported_strategies": policy.get("selector_supported_strategies") or [],
            "pending_engine_strategies": policy.get("pending_engine_strategies") or [],
            "strategy_policy_reason": policy.get("reason"),
            "strategy_policy_status": policy.get("status") or "PENDING_MARKET_REGIME",
            "status": status,
        })
    return plans


def _trade_plan_for(item: Mapping[str, Any]) -> dict[str, Any]:
    return next(iter(_build_trade_plan([item])), {})



def _csv_rows(report: Mapping[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for item in report.get("setups", []):
        technical = item.get("technical") or {}
        quant = item.get("quantitative") or {}
        factors = quant.get("factor_scores") or {}
        diagnostics = item.get("quant_diagnostics") or {}
        contributions = diagnostics.get("factor_contributions") or {}
        ai = item.get("ai_assessment") or {}
        options = item.get("options") or {}
        policy = item.get("strategy_policy") or {}
        spread = options.get("selected_spread") or {}
        long_leg = spread.get("long_leg") or {}
        short_leg = spread.get("short_leg") or {}
        rows.append({
            "ticker": technical.get("ticker"),
            "style": technical.get("style"),
            "timeframe": technical.get("timeframe"),
            "direction": technical.get("direction"),
            "status": technical.get("status"),
            "rsi": technical.get("rsi"),
            "k": technical.get("k"),
            "d": technical.get("d"),
            "j": technical.get("j"),
            "crossover_recent": technical.get("crossover_recent"),
            "technical_reason": technical.get("reason"),
            "eligibility": item.get("eligibility"),
            "directional_conflict": technical.get("ticker") in report.get("directional_conflicts", {}),
            "quant_score": quant.get("score"),
            "quant_classification": quant.get("classification"),
            "quant_complete": quant.get("complete"),
            "quant_missing_factors": ";".join(quant.get("missing_factors") or []),
            "quant_reasons": ";".join(diagnostics.get("reasons") or []),
            "quant_contribution_relative_strength": contributions.get("relative_strength"),
            "quant_contribution_setup_quality": contributions.get("setup_quality"),
            "quant_contribution_trend_strength": contributions.get("trend_strength"),
            "quant_contribution_relative_volume": contributions.get("relative_volume"),
            "quant_contribution_liquidity": contributions.get("liquidity"),
            "quant_relative_strength": factors.get("relative_strength"),
            "quant_setup_quality": factors.get("setup_quality"),
            "quant_trend_strength": factors.get("trend_strength"),
            "quant_relative_volume": factors.get("relative_volume"),
            "quant_liquidity": factors.get("liquidity"),
            "ai_score": ai.get("ai_score"),
            "ai_confidence": ai.get("confidence"),
            "ai_veto": ai.get("veto"),
            "ai_summary": ai.get("summary"),
            "option_type": spread.get("option_type"),
            "expiration_date": spread.get("expiration_date") or options.get("expiration_date"),
            "long_contract": long_leg.get("symbol"),
            "long_strike": long_leg.get("strike"),
            "long_ask": long_leg.get("ask"),
            "short_contract": short_leg.get("symbol"),
            "short_strike": short_leg.get("strike"),
            "short_bid": short_leg.get("bid"),
            "net_debit": spread.get("net_debit"),
            "max_loss": spread.get("max_loss"),
            "max_profit": spread.get("max_profit"),
            "reward_risk_ratio": spread.get("reward_risk_ratio") or options.get("best_reward_risk_ratio"),
            "options_reason": options.get("reason"),
            "trade_plan_status": _trade_plan_for(item).get("status"),
            "stock_reference_price": (item.get("price_plan") or {}).get("reference_close"),
            "stock_entry_trigger": (item.get("price_plan") or {}).get("entry_trigger"),
            "stock_stop_loss": (item.get("price_plan") or {}).get("stop_loss"),
            "stock_target": (item.get("price_plan") or {}).get("target"),
            "stock_support": (item.get("price_plan") or {}).get("support_20_bar"),
            "stock_resistance": (item.get("price_plan") or {}).get("resistance_20_bar"),
            "stock_atr": (item.get("price_plan") or {}).get("atr"),
            "trade_plan_strategy": _trade_plan_for(item).get("strategy"),
            "trade_plan_expiration": options.get("expiration_date"),
            "trade_plan_max_loss": spread.get("max_loss"),
            "trade_plan_max_profit": spread.get("max_profit"),
            "trade_plan_risk_reward": spread.get("reward_risk_ratio"),
            "ai_reason": ai.get("summary"),
            "spy_regime": (policy.get("spy_regime") or {}).get("regime"),
            "stock_regime": (policy.get("stock_regime") or {}).get("regime"),
            "combined_regime": policy.get("combined_regime"),
            "allowed_strategies": ";".join(policy.get("allowed_strategies") or []),
            "blocked_strategies": ";".join(policy.get("blocked_strategies") or []),
            "selector_supported_strategies": ";".join(policy.get("selector_supported_strategies") or []),
            "pending_engine_strategies": ";".join(policy.get("pending_engine_strategies") or []),
            "strategy_policy_status": policy.get("status") or "PENDING_MARKET_REGIME",
            "strategy_policy_reason": policy.get("reason"),
        })
    return rows


def render_json(report: Mapping[str, Any]) -> str:
    """Serialize a report as strict, stable, pretty-printed JSON."""
    return json.dumps(_json_value(report), indent=2, sort_keys=True, allow_nan=False) + "\n"


def render_csv(report: Mapping[str, Any]) -> str:
    """Render one row per technical setup, preserving blanks for absent data."""
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=CSV_FIELDS, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(_csv_rows(report))
    return buffer.getvalue()


def render_html(report: Mapping[str, Any]) -> str:
    """Render a self-contained, escaped HTML summary and setup table."""
    summary = report.get("summary", {})
    rows = _csv_rows(report)
    headings = (
        "Ticker", "Style", "Direction", "Technical", "Eligibility",
        "Conflict", "Quant", "Quant class", "RS", "Setup", "Trend",
        "RVol", "Liquidity", "AI", "Options R/R", "Reason",
    )
    body = []
    setups_by_id = {item.get("id"): item for item in report.get("setups", [])}
    for row in rows:
        source = setups_by_id.get(
            f'{row["ticker"]}_{row["style"]}_{row["direction"]}', {}
        )
        ai_value = row["ai_score"]
        if source.get("ai_assessment") is None:
            ai_display = "Not run"
        else:
            ai_display = "No score" if ai_value is None else ai_value
        if source.get("options") is None:
            options_display = "Not evaluated"
        else:
            options_display = (
                "No R/R" if row["reward_risk_ratio"] is None
                else row["reward_risk_ratio"]
            )
        values = (
            row["ticker"], row["style"], row["direction"], row["status"],
            row["eligibility"], row["directional_conflict"],
            row["quant_score"], row["quant_classification"],
            row["quant_relative_strength"], row["quant_setup_quality"],
            row["quant_trend_strength"], row["quant_relative_volume"],
            row["quant_liquidity"], ai_display, options_display,
            row["technical_reason"],
        )
        body.append("<tr>" + "".join(
            f"<td>{html.escape('' if value is None else str(value))}</td>"
            for value in values
        ) + "</tr>")
    heading_html = "".join(f"<th>{html.escape(value)}</th>" for value in headings)

    trade_plan_rows = []
    for plan in report.get("trade_plan", []):
        values = tuple(plan.get(key) for key in (
            "ticker", "style", "direction", "quant_score", "quant_classification",
            "ai_score", "ai_confidence", "technical_reason", "quant_reason", "ai_reason",
            "reference_price", "entry_trigger", "stop_loss", "target", "support",
            "resistance", "strategy", "expiration_date", "long_contract", "short_contract",
            "max_loss", "max_profit", "reward_risk_ratio", "status",
        ))
        trade_plan_rows.append("<tr>" + "".join(
            f"<td>{html.escape('' if value is None else str(value))}</td>" for value in values
        ) + "</tr>")
    trade_plan_headings = (
        "Ticker", "Style", "Direction", "Quant score", "Quant class", "AI score",
        "AI confidence", "Technical reason", "Quant reason", "AI reason",
        "Underlying ref", "Entry trigger", "Stop loss", "Target", "Support",
        "Resistance", "Strategy", "Expiration", "Long contract", "Short contract",
        "Max risk", "Max profit", "R/R", "SPY regime", "Stock regime",
        "Combined regime", "Allowed strategies", "Blocked strategies",
        "Selector-supported strategies", "Pending strategy engines", "Policy status", "Policy reason", "Status",
    )
    trade_plan_head = "".join(f"<th>{html.escape(label)}</th>" for label in trade_plan_headings)
    trade_plan_html = (
        "<h2>TRADE PLAN</h2>"
        "<p>Entry, stop and target are underlying-price levels from the latest completed candle, ATR and a 2R target. The newest provider candle is excluded conservatively. Option data is separate. Missing enrichment remains unavailable; this is an analytical plan, not an order.</p>"
        + (f"<table><thead><tr>{trade_plan_head}</tr></thead><tbody>{''.join(trade_plan_rows)}</tbody></table>" if trade_plan_rows else "<p>No trade-plan rows.</p>")
    )

    ranking_sections = []
    ranking_labels = (
        ("actionable", "Actionable candidates"),
        ("watchlist", "Watchlist candidates"),
        ("research", "Research rankings (not actionable)"),
    )
    for ranking_key, ranking_title in ranking_labels:
        ranking = report.get("rankings", {}).get(ranking_key, {})
        ranking_rows = []
        for direction in ("bullish", "bearish"):
            for candidate in ranking.get(direction, []):
                ranking_rows.append((
                    candidate.get("ticker"), candidate.get("style"),
                    direction.upper(), candidate.get("score"),
                    candidate.get("classification"), candidate.get("eligibility"),
                    candidate.get("directional_conflict"),
                ))
        ranking_rows.sort(
            key=lambda values: (
                -float(values[3]) if values[3] is not None else float("inf"),
                str(values[0]), str(values[1]), str(values[2]),
            )
        )
        ranking_body = "".join(
            "<tr>" + "".join(
                f"<td>{html.escape('' if value is None else str(value))}</td>"
                for value in values
            ) + "</tr>"
            for values in ranking_rows
        )
        ranking_head = "".join(
            f"<th>{html.escape(label)}</th>"
            for label in (
                "Ticker", "Style", "Direction", "Quant score",
                "Quant class", "Eligibility", "Conflict",
            )
        )
        ranking_sections.append(
            f"<h2>{html.escape(ranking_title)}</h2>"
            + (
                f"<table><thead><tr>{ranking_head}</tr></thead><tbody>{ranking_body}</tbody></table>"
                if ranking_body else "<p>No candidates.</p>"
            )
        )
    ranking_html = "".join(ranking_sections)

    # Show technical qualification and Quant rejection as separate decision layers.
    # A setup may intentionally appear in both views when its technical signal
    # qualifies but the independent Quant gate rejects it.
    decision_sections = []
    decision_groups = (
        ("QUALIFIED — SHORT_TERM", lambda item: (
            item.get("technical", {}).get("status") == "QUALIFIED"
            and item.get("technical", {}).get("style") == "SHORT_TERM"
        )),
        ("QUALIFIED — SWING", lambda item: (
            item.get("technical", {}).get("status") == "QUALIFIED"
            and item.get("technical", {}).get("style") == "SWING"
        )),
        ("REJECTED BY QUANT — SHORT_TERM", lambda item: (
            item.get("eligibility") == "REJECTED_BY_QUANT"
            and item.get("technical", {}).get("style") == "SHORT_TERM"
        )),
        ("REJECTED BY QUANT — SWING", lambda item: (
            item.get("eligibility") == "REJECTED_BY_QUANT"
            and item.get("technical", {}).get("style") == "SWING"
        )),
    )
    decision_head = "".join(
        f"<th>{html.escape(label)}</th>"
        for label in (
            "Ticker", "Direction", "Technical", "Quant score",
            "Quant class", "Eligibility", "Conflict", "Reason",
        )
    )
    for section_title, predicate in decision_groups:
        candidates = [item for item in report.get("setups", []) if predicate(item)]
        candidates.sort(
            key=lambda item: (
                -(item.get("quantitative") or {}).get("score", -1.0),
                item.get("technical", {}).get("ticker", ""),
                item.get("technical", {}).get("direction", ""),
            )
        )
        decision_rows = []
        for item in candidates:
            technical = item.get("technical", {})
            quantitative = item.get("quantitative") or {}
            diagnostics = item.get("quant_diagnostics") or {}
            reasons = [technical.get("reason", "")]
            reasons.extend(diagnostics.get("reasons", []))
            values = (
                technical.get("ticker"), technical.get("direction"),
                technical.get("status"), quantitative.get("score"),
                quantitative.get("classification"), item.get("eligibility"),
                item.get("directional_conflict", False),
                " ".join(reason for reason in reasons if reason),
            )
            decision_rows.append(
                "<tr>" + "".join(
                    f"<td>{html.escape('' if value is None else str(value))}</td>"
                    for value in values
                ) + "</tr>"
            )
        decision_sections.append(
            f"<h2>{html.escape(section_title)} ({len(candidates)})</h2>"
            + (
                f"<table><thead><tr>{decision_head}</tr></thead><tbody>{''.join(decision_rows)}</tbody></table>"
                if decision_rows else "<p>No candidates.</p>"
            )
        )
    decision_html = (
        "<h2>Technical qualification and Quant decisions</h2>"
        "<p>QUALIFIED tables show technical signals. REJECTED BY QUANT tables show "
        "signals rejected by the independent Quant gate; a setup can appear in both views.</p>"
        + "".join(decision_sections)
    )
    return (
        "<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">"
        "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">"
        "<title>ScanGrok scan report</title><style>"
        "body{font:14px system-ui,sans-serif;margin:2rem;color:#20242a}"
        "table{border-collapse:collapse;width:100%;margin-top:1rem}"
        "th,td{border:1px solid #d7dce2;padding:.5rem;text-align:left}"
        "th{background:#f2f4f7}td:last-child{min-width:18rem}"
        "</style></head><body><h1>ScanGrok scan report</h1>"
        f"<p>Generated: {html.escape(str(report.get('generated_at', '')))}</p>"
        f"<p>Tickers scanned: {html.escape(str(summary.get('tickers_scanned', 0)))}"
        f" · Qualified: {html.escape(str(summary.get('qualified', 0)))}"
        f" · Watchlist: {html.escape(str(summary.get('watchlist', 0)))}"
        f" · Quant scored: {html.escape(str(summary.get('quant_scored', 0)))}"
        f" · Quant incomplete: {html.escape(str(summary.get('quant_incomplete', 0)))}"
        f" · Actionable: {html.escape(str(summary.get('actionable_candidates', 0)))}"
        f" · Quant watchlist: {html.escape(str(summary.get('quant_watchlist_candidates', 0)))}"
        f" · Direction conflicts: {html.escape(str(summary.get('directional_conflicts', 0)))}</p>"
        "<p>Actionable candidates require technical QUALIFIED plus Quant QUALIFIED or HIGH_QUALITY. "
        "Quant scores are analytical filters, not probabilities of profit.</p>"
        "<p>AI score is advisory and is not a probability of profit. "
        "Not run / Not evaluated means no AI assessment or options analysis was supplied for that setup.</p>"
        f"<table><thead><tr>{heading_html}</tr></thead><tbody>{''.join(body)}</tbody></table>"
        f"{trade_plan_html}"
        f"{decision_html}"
        f"{ranking_html}"
        "</body></html>\n"
    )


def write_scan_report(
    report: Mapping[str, Any],
    output_dir: str | Path,
    *,
    formats: Sequence[str] = ("json", "csv", "html"),
) -> dict[str, Path]:
    """Write selected report formats and return their exact output paths."""
    selected = tuple(dict.fromkeys(value.lower() for value in formats))
    renderers = {"json": render_json, "csv": render_csv, "html": render_html}
    unsupported = set(selected) - set(renderers)
    if unsupported:
        raise ValueError(f"Unsupported report format(s): {', '.join(sorted(unsupported))}.")
    if not selected:
        raise ValueError("At least one report format must be selected.")

    timestamp = datetime.fromisoformat(str(report["generated_at"]))
    stem = timestamp.strftime("scangrok_%Y%m%dT%H%M%SZ")
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    paths = {}
    for file_format in selected:
        path = directory / f"{stem}.{file_format}"
        path.write_text(renderers[file_format](report), encoding="utf-8", newline="")
        paths[file_format] = path
    return paths
