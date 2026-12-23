from datetime import datetime, timezone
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
        generated_at=datetime(2026, 12, 22, 17, tzinfo=timezone.utc),
        provider_provenance={"price": "public", "liquidity": "yahoo"},
    )

    assert report["report_version"] == "16.8"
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
    assert '"report_version": "16.8"' in render_json(report)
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
