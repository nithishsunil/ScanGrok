from datetime import UTC, datetime
from pathlib import Path

import pytest

from scangrok.reporting.report_builder import (
    build_scan_report,
    render_csv,
    render_html,
    render_json,
    setup_report_key,
    write_scan_report,
)
from scangrok.scanner.dual_style_engine import (
    Direction,
    SetupResult,
    SetupStatus,
    TradeStyle,
)
from scangrok.scanner.multi_ticker_engine import ScanBatch
from scangrok.scanner.scoring import ScoreResult


def _setup(status=SetupStatus.QUALIFIED):
    return SetupResult(
        ticker="AAPL",
        style=TradeStyle.SHORT_TERM,
        timeframe="5m",
        direction=Direction.BULLISH,
        status=status,
        rsi=42.5,
        k=22.0,
        d=18.0,
        j=30.0,
        crossover_recent=True,
        reason="Bullish RSI zone and recent KDJ crossover.",
        bars=100,
    )


def _batch(*setups):
    return ScanBatch(
        results=tuple(setups),
        errors={"BAD": "bad source"} if not setups else {},
        tickers_submitted=1,
        tickers_scanned=1 if setups else 0,
    )


def test_build_report_includes_summary_and_technical_details():
    setup = _setup()
    report = build_scan_report(
        _batch(setup),
        generated_at=datetime(2026, 12, 22, 17, tzinfo=UTC),
        provider_provenance={"price": "public", "liquidity": "yahoo"},
    )

    assert report["report_version"] == "16.11"
    assert report["summary"]["qualified"] == 1
    assert report["setups"][0]["technical"]["rsi"] == 42.5
    assert report["provider_provenance"] == {
        "price": "public",
        "liquidity": "yahoo",
    }
    assert report["setups"][0]["quantitative"] is None
    assert report["setups"][0]["ai_assessment"] is None


def test_setup_report_key_is_stable():
    assert setup_report_key(_setup()) == "AAPL_SHORT_TERM_BULLISH"


def test_json_csv_and_html_renderers_are_safe():
    report = build_scan_report(_batch(_setup()))
    assert '"report_version": "16.11"' in render_json(report)
    csv_text = render_csv(report)
    assert "AAPL,SHORT_TERM,5m,BULLISH,QUALIFIED" in csv_text
    html_text = render_html(report)
    assert "<h1>ScanGrok scan report</h1>" in html_text
    assert "not a probability of profit" in html_text


def test_html_escapes_user_controlled_text():
    setup = _setup()
    setup = SetupResult(**{**setup.__dict__, "reason": "<script>alert(1)</script>"})
    html_text = render_html(build_scan_report(_batch(setup)))
    assert "<script>" not in html_text
    assert "&lt;script&gt;" in html_text


def test_write_report_creates_selected_formats(tmp_path: Path):
    report = build_scan_report(_batch(_setup()))
    paths = write_scan_report(report, tmp_path, formats=("json", "csv"))
    assert set(paths) == {"json", "csv"}
    assert all(path.exists() for path in paths.values())
    assert paths["json"].read_text(encoding="utf-8").startswith("{")
    assert not (tmp_path / "scangrok_20261222T000000Z.html").exists()


def test_write_report_rejects_unknown_format(tmp_path: Path):
    report = build_scan_report(_batch(_setup()))
    with pytest.raises(ValueError, match="Unsupported"):
        write_scan_report(report, tmp_path, formats=("pdf",))


def test_report_requires_timezone_aware_timestamp():
    with pytest.raises(ValueError, match="timezone-aware"):
        build_scan_report(
            _batch(_setup()),
            generated_at=datetime(2026, 12, 22, 17),
        )



def _score(value, classification):
    return ScoreResult(
        score=value,
        factor_scores={
            "relative_strength": 80.0,
            "setup_quality": 70.0,
            "trend_strength": 60.0,
            "relative_volume": 50.0,
            "liquidity": 90.0,
        },
        missing_factors=(),
        classification=classification,
        complete=True,
    )


def test_actionable_ranking_requires_technical_qualification_and_quant_acceptance():
    qualified = _setup(SetupStatus.QUALIFIED)
    no_setup = SetupResult(
        ticker="NVDA",
        style=TradeStyle.SWING,
        timeframe="1d",
        direction=Direction.BULLISH,
        status=SetupStatus.NO_SETUP,
        rsi=42.5, k=22.0, d=18.0, j=30.0,
        crossover_recent=False, reason="No technical setup.", bars=100,
    )
    swing_research = SetupResult(
        ticker="AAPL",
        style=TradeStyle.SWING,
        timeframe="1d",
        direction=Direction.BULLISH,
        status=SetupStatus.NO_SETUP,
        rsi=42.5, k=22.0, d=18.0, j=30.0,
        crossover_recent=False, reason="No swing setup.", bars=100,
    )
    rejected = SetupResult(
        ticker="MSFT",
        style=TradeStyle.SHORT_TERM,
        timeframe="5m",
        direction=Direction.BULLISH,
        status=SetupStatus.QUALIFIED,
        rsi=42.5, k=22.0, d=18.0, j=30.0,
        crossover_recent=True, reason="Qualified technical setup.", bars=100,
    )
    report = build_scan_report(
        _batch(qualified, no_setup, swing_research, rejected),
        quant_scores={
            "AAPL_SHORT_TERM_BULLISH": _score(88.0, "HIGH_QUALITY"),
            "AAPL_SWING_BULLISH": _score(95.0, "HIGH_QUALITY"),
            "NVDA_SWING_BULLISH": _score(91.0, "HIGH_QUALITY"),
            "MSFT_SHORT_TERM_BULLISH": _score(42.0, "REJECT"),
        },
    )
    actionable = report["rankings"]["actionable"]["bullish"]
    research = report["rankings"]["research"]["bullish"]
    assert [item["id"] for item in actionable] == ["AAPL_SHORT_TERM_BULLISH"]
    assert "AAPL_SWING_BULLISH" not in [item["id"] for item in actionable]
    assert "AAPL_SWING_BULLISH" in [item["id"] for item in research]
    assert "NVDA_SWING_BULLISH" not in [item["id"] for item in actionable]
    assert report["setups"][1]["eligibility"] == "INELIGIBLE_NO_SETUP"
    assert report["setups"][3]["eligibility"] == "REJECTED_BY_QUANT"

def test_directional_conflict_is_reported_without_rejecting_either_setup():
    short_bearish = SetupResult(
        ticker="ACN", style=TradeStyle.SHORT_TERM, timeframe="5m",
        direction=Direction.BEARISH, status=SetupStatus.QUALIFIED,
        rsi=70.0, k=70.0, d=75.0, j=60.0,
        crossover_recent=True, reason="Short bearish.", bars=100,
    )
    swing_bullish = SetupResult(
        ticker="ACN", style=TradeStyle.SWING, timeframe="1d",
        direction=Direction.BULLISH, status=SetupStatus.WATCHLIST,
        rsi=30.0, k=30.0, d=25.0, j=40.0,
        crossover_recent=False, reason="Swing bullish watchlist.", bars=100,
    )
    report = build_scan_report(_batch(short_bearish, swing_bullish))
    assert report["directional_conflicts"]["ACN"]["conflict"] is True
    assert report["setups"][0]["eligibility"] == "PENDING_QUANT"
    assert report["setups"][1]["eligibility"] == "WATCHLIST"


def test_quant_contributions_and_rejection_reasons_are_exposed():
    setup = _setup()
    report = build_scan_report(
        _batch(setup),
        quant_scores={"AAPL_SHORT_TERM_BULLISH": _score(42.0, "REJECT")},
    )
    item = report["setups"][0]
    assert item["quant_diagnostics"]["factor_contributions"]["relative_strength"] == 24.0
    assert any("below the 65-point" in reason for reason in item["quant_diagnostics"]["reasons"])
    csv_text = render_csv(report)
    assert "quant_contribution_relative_strength" in csv_text
    assert "REJECTED_BY_QUANT" in csv_text
    assert "Eligibility" in render_html(report)


def test_html_shows_sorted_quant_rankings_and_explicit_missing_enrichment_status():
    aapl = _setup()
    nvda = SetupResult(
        ticker="NVDA", style=TradeStyle.SWING, timeframe="1d",
        direction=Direction.BULLISH, status=SetupStatus.WATCHLIST,
        rsi=55.0, k=60.0, d=58.0, j=64.0,
        crossover_recent=False, reason="Swing watchlist.", bars=100,
    )
    msft = SetupResult(
        ticker="MSFT", style=TradeStyle.SHORT_TERM, timeframe="5m",
        direction=Direction.BEARISH, status=SetupStatus.QUALIFIED,
        rsi=70.0, k=75.0, d=78.0, j=69.0,
        crossover_recent=True, reason="Bearish setup.", bars=100,
    )
    report = build_scan_report(
        _batch(aapl, nvda, msft),
        quant_scores={
            "AAPL_SHORT_TERM_BULLISH": _score(70.0, "QUALIFIED"),
            "NVDA_SWING_BULLISH": _score(80.0, "QUALIFIED"),
            "MSFT_SHORT_TERM_BEARISH": _score(90.0, "HIGH_QUALITY"),
        },
    )
    html_text = render_html(report)
    research_section = html_text.split(
        "<h2>Research rankings (not actionable)</h2>", 1
    )[1]
    assert research_section.index("MSFT") < research_section.index("NVDA")
    assert research_section.index("NVDA") < research_section.index("AAPL")
    assert "Not run" in html_text
    assert "Not evaluated" in html_text


def test_html_splits_technical_qualified_and_quant_rejected_tables_by_style():
    short_term = _setup()
    swing = SetupResult(
        ticker="MSFT", style=TradeStyle.SWING, timeframe="1d",
        direction=Direction.BEARISH, status=SetupStatus.QUALIFIED,
        rsi=72.0, k=78.0, d=82.0, j=70.0,
        crossover_recent=True, reason="Swing bearish crossover.", bars=300,
    )
    report = build_scan_report(
        _batch(short_term, swing),
        quant_scores={
            "AAPL_SHORT_TERM_BULLISH": _score(48.0, "REJECT"),
            "MSFT_SWING_BEARISH": _score(52.0, "REJECT"),
        },
    )

    html_text = render_html(report)
    assert "QUALIFIED — SHORT_TERM (1)" in html_text
    assert "QUALIFIED — SWING (1)" in html_text
    assert "REJECTED BY QUANT — SHORT_TERM (1)" in html_text
    assert "REJECTED BY QUANT — SWING (1)" in html_text
    assert "a setup can appear in both views" in html_text
    assert html_text.count("<td>AAPL</td>") >= 2
    assert html_text.count("<td>MSFT</td>") >= 2


def test_trade_plan_is_separate_and_exposes_reasons_and_underlying_levels():
    setup = _setup()
    setup = SetupResult(**{**setup.__dict__, "price_plan": {
        "reference_close": 101.0, "entry_trigger": 102.0,
        "stop_loss": 99.0, "target": 108.0, "support_20_bar": 98.0,
        "resistance_20_bar": 104.0, "atr": 2.0,
        "signal_bar_timestamp": "2026-12-24 15:55",
        "entry_rule": "Break above signal high.", "invalidation_rule": "Break below stop.",
        "calculation_basis": "Completed candle.",
    }, "strategy_policy": {"status": "APPROVED_DIRECTIONAL",
        "spy_regime": {"regime": "BULLISH", "reason": "SPY uptrend"},
        "stock_regime": {"regime": "BULLISH", "reason": "Stock uptrend"},
        "combined_regime": "SPY_BULLISH__STOCK_BULLISH",
        "allowed_strategies": ["LONG_CALL", "BULL_CALL_DEBIT_SPREAD"],
        "blocked_strategies": ["IRON_CONDOR", "IRON_BUTTERFLY"],
        "reason": "Both trends bullish."}})
    report = build_scan_report(_batch(setup), quant_scores={
        "AAPL_SHORT_TERM_BULLISH": _score(88.0, "HIGH_QUALITY"),
    })
    assert len(report["trade_plan"]) == 1
    plan = report["trade_plan"][0]
    assert plan["quant_score"] == 88.0
    assert plan["technical_reason"] == setup.reason
    assert plan["entry_trigger"] == 102.0
    assert plan["stop_loss"] == 99.0
    assert plan["target"] == 108.0
    assert plan["expiration_date"] is None
    assert plan["status"] == "PENDING_OPTION_DATA"
    assert "<h2>TRADE PLAN</h2>" in render_html(report)
    assert "Underlying ref" in render_html(report)
    assert "stock_entry_trigger" in render_csv(report)


def test_trade_plan_fails_closed_when_market_regime_is_missing():
    setup = _setup()
    report = build_scan_report(
        _batch(setup),
        quant_scores={"AAPL_SHORT_TERM_BULLISH": _score(88.0, "HIGH_QUALITY")},
    )
    plan = report["trade_plan"][0]
    assert plan["strategy_policy_status"] == "PENDING_MARKET_REGIME"
    assert plan["allowed_strategies"] == []
    assert plan["status"] == "PENDING_MARKET_REGIME"
