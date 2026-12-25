"""Tests for qualified-setup options strategy selection."""
from datetime import date
from decimal import Decimal

import pytest

from scangrok.brokerage.options_models import (
    OptionChain,
    OptionContractQuote,
    OptionGreeks,
)
from scangrok.options.strategy_selector import (
    evaluate_qualified_setups,
    evaluate_setup_chain,
)
from scangrok.scanner.dual_style_engine import (
    Direction,
    SetupResult,
    SetupStatus,
    TradeStyle,
)
from scangrok.scanner.multi_ticker_engine import ScanBatch, evaluate_scan_options


def make_setup(*, status=SetupStatus.QUALIFIED, direction=Direction.BULLISH):
    return SetupResult(
        ticker="AAPL", style=TradeStyle.SHORT_TERM, timeframe="5m",
        direction=direction, status=status, rsi=40.0, k=20.0, d=15.0, j=30.0,
        crossover_recent=True, reason="qualified test setup", bars=100,
        strategy_policy={
            "status": "APPROVED_DIRECTIONAL",
            "allowed_strategies": (
                ["LONG_CALL", "BULL_CALL_DEBIT_SPREAD"]
                if direction == Direction.BULLISH
                else ["LONG_PUT", "BEAR_PUT_DEBIT_SPREAD"]
            ),
        },
    )


def make_contract(symbol, option_type, strike, bid, ask, delta):
    return OptionContractQuote(
        symbol=symbol, underlying="AAPL", expiration_date="2026-12-25",
        option_type=option_type, strike=Decimal(strike), bid=Decimal(bid),
        ask=Decimal(ask), last=None, mid_price=None, bid_size=10, ask_size=10,
        volume=100, open_interest=500, last_timestamp=None, outcome="SUCCESS",
        greeks=OptionGreeks(delta=Decimal(delta)),
    )


def make_chain(option_type="CALL"):
    if option_type == "CALL":
        calls = (
            make_contract("AAPL261225C00200000", "CALL", "200", "4.00", "4.10", "0.60"),
            make_contract("AAPL261225C00205000", "CALL", "205", "1.00", "1.10", "0.40"),
        )
        return OptionChain("AAPL", "2026-12-25", calls, ())
    puts = (
        make_contract("AAPL261225P00200000", "PUT", "200", "4.00", "4.10", "-0.60"),
        make_contract("AAPL261225P00190000", "PUT", "190", "0.52", "0.58", "-0.40"),
    )
    return OptionChain("AAPL", "2026-12-25", (), puts)


def test_bullish_call_spread_fails_minimum_rr_using_ask_and_bid():
    result = evaluate_setup_chain(make_setup(), make_chain())
    assert result.selected_spread is None
    assert result.best_reward_risk_ratio == Decimal(190) / Decimal(310)


def test_bearish_put_spread_meets_minimum_rr():
    result = evaluate_setup_chain(make_setup(direction=Direction.BEARISH), make_chain("PUT"))
    assert result.selected_spread is not None
    spread = result.selected_spread
    assert spread.option_type == "PUT"
    assert spread.long_leg.strike == Decimal(200)
    assert spread.short_leg.strike == Decimal(190)
    assert spread.net_debit == Decimal("3.58")
    assert spread.reward_risk_ratio > Decimal("1.5")


def test_nonqualified_setup_is_skipped():
    result = evaluate_setup_chain(
        make_setup(status=SetupStatus.WATCHLIST), make_chain()
    )
    assert result.selected_spread is None
    assert "not QUALIFIED" in result.reason


def test_invalid_reward_risk_threshold_rejected():
    with pytest.raises(ValueError, match="Decimal"):
        evaluate_setup_chain(make_setup(), make_chain(), min_reward_risk_ratio=1.5)


class FakeProvider:
    def __init__(self, chain):
        self.chain = chain
        self.expiration_calls = []
        self.chain_calls = []

    def get_expirations(self, symbol, *, instrument_type="EQUITY"):
        self.expiration_calls.append((symbol, instrument_type))
        return ["2026-12-19", "bad-date", "2026-12-25", "2027-01-02"]

    def get_chain(self, symbol, expiration_date, *, instrument_type="EQUITY"):
        self.chain_calls.append((symbol, expiration_date, instrument_type))
        return self.chain


def test_batch_fetches_once_per_ticker_and_skips_nonqualified():
    provider = FakeProvider(make_chain())
    setups = [
        make_setup(),
        make_setup(direction=Direction.BEARISH),
        make_setup(status=SetupStatus.WATCHLIST),
    ]
    result = evaluate_qualified_setups(
        setups, provider, as_of_date=date(2026, 12, 22)
    )
    assert len(result.results) == 2
    assert result.errors == {}
    assert provider.expiration_calls == [("AAPL", "EQUITY")]
    assert provider.chain_calls == [("AAPL", "2026-12-25", "EQUITY")]


def test_provider_errors_are_isolated_by_setup():
    class FailingProvider(FakeProvider):
        def get_expirations(self, symbol, *, instrument_type="EQUITY"):
            raise RuntimeError("Public API unavailable")

    result = evaluate_qualified_setups([make_setup()], FailingProvider(make_chain()))
    assert result.results == ()
    assert result.errors == {"AAPL_SHORT_TERM_BULLISH": "Public API unavailable"}


def test_no_future_expiration_returns_actionable_result():
    class ExpiredProvider(FakeProvider):
        def get_expirations(self, symbol, *, instrument_type="EQUITY"):
            return ["2026-12-19", "not-a-date"]

    result = evaluate_qualified_setups(
        [make_setup()], ExpiredProvider(make_chain()),
        as_of_date=date(2026, 12, 22),
    )
    assert len(result.results) == 1
    assert result.results[0].expiration_date is None
    assert "no valid expiration" in result.results[0].reason


def test_scanner_integration_passes_only_qualified_setups_to_options_provider():
    provider = FakeProvider(make_chain())
    qualified = make_setup()
    watchlist = make_setup(status=SetupStatus.WATCHLIST)
    batch = ScanBatch(
        results=(qualified, watchlist),
        errors={},
        tickers_submitted=1,
        tickers_scanned=1,
    )

    result = evaluate_scan_options(
        batch, provider, as_of_date=date(2026, 12, 22)
    )

    assert len(result.results) == 1
    assert result.results[0].setup == qualified
    assert provider.expiration_calls == [("AAPL", "EQUITY")]
    assert provider.chain_calls == [("AAPL", "2026-12-25", "EQUITY")]


def test_scanner_integration_loads_options_thresholds_from_settings():
    provider = FakeProvider(make_chain())
    batch = ScanBatch(
        results=(make_setup(),), errors={},
        tickers_submitted=1, tickers_scanned=1,
    )
    result = evaluate_scan_options(
        batch,
        provider,
        as_of_date=date(2026, 12, 22),
        settings={
            "options": {
                "min_reward_risk_ratio": 2.0,
                "eligibility": {
                    "min_open_interest": 100,
                    "min_volume": 10,
                    "max_bid_ask_spread_pct": 0.15,
                    "min_abs_delta": 0.30,
                    "max_abs_delta": 0.70,
                },
            },
            "brokerage": {"risk_limits": {"max_risk_per_trade": 500}},
        },
    )
    assert len(result.results) == 1
    assert result.results[0].selected_spread is None
    assert "2.0:1" in result.results[0].reason


def test_debit_spread_can_use_lower_delta_short_leg():
    calls = (
        make_contract("AAPL261225C00200000", "CALL", "200", "4.00", "4.10", "0.60"),
        make_contract("AAPL261225C00210000", "CALL", "210", "0.30", "0.32", "0.20"),
    )
    chain = OptionChain("AAPL", "2026-12-25", calls, ())
    result = evaluate_setup_chain(make_setup(), chain)

    assert result.selected_spread is not None
    assert result.selected_spread.short_leg.strike == Decimal(210)
    assert result.selected_spread.short_leg.greeks.delta == Decimal("0.20")
    assert result.selected_spread.reward_risk_ratio >= Decimal("1.5")


def test_selector_rejects_spread_above_configured_per_trade_risk():
    result = evaluate_setup_chain(
        make_setup(direction=Direction.BEARISH),
        make_chain("PUT"),
        max_risk_per_trade=Decimal("300"),
    )
    assert result.selected_spread is None
    assert "configured $300 per-trade risk limit" in result.reason


def test_scanner_integration_reads_per_trade_risk_from_brokerage_settings():
    provider = FakeProvider(make_chain("PUT"))
    batch = ScanBatch(
        results=(make_setup(direction=Direction.BEARISH),),
        errors={},
        tickers_submitted=1,
        tickers_scanned=1,
    )
    result = evaluate_scan_options(
        batch,
        provider,
        as_of_date=date(2026, 12, 22),
        settings={
            "options": {
                "min_reward_risk_ratio": 1.5,
                "eligibility": {
                    "min_open_interest": 100,
                    "min_volume": 10,
                    "max_bid_ask_spread_pct": 0.15,
                    "min_abs_delta": 0.30,
                    "max_abs_delta": 0.70,
                },
                "provider": {"enabled": True, "instrument_type": "EQUITY"},
            },
            "brokerage": {"risk_limits": {"max_risk_per_trade": 300}},
        },
    )
    assert len(result.results) == 1
    assert result.results[0].selected_spread is None
    assert "configured $300 per-trade risk limit" in result.results[0].reason


def test_scanner_integration_fails_closed_without_strategy_policy():
    provider = FakeProvider(make_chain())
    setup = make_setup()
    setup = SetupResult(**{**setup.__dict__, "strategy_policy": None})
    batch = ScanBatch(results=(setup,), errors={}, tickers_submitted=1, tickers_scanned=1)
    result = evaluate_scan_options(batch, provider, as_of_date=date(2026, 12, 22))
    assert result.results == ()
    assert provider.expiration_calls == []


def test_scanner_integration_rejects_option_direction_not_allowed_by_regime():
    provider = FakeProvider(make_chain("PUT"))
    setup = make_setup(direction=Direction.BEARISH)
    setup = SetupResult(**{**setup.__dict__, "strategy_policy": {
        "status": "APPROVED_DIRECTIONAL",
        "allowed_strategies": ["LONG_CALL", "BULL_CALL_DEBIT_SPREAD"],
    }})
    batch = ScanBatch(results=(setup,), errors={}, tickers_submitted=1, tickers_scanned=1)
    result = evaluate_scan_options(batch, provider, as_of_date=date(2026, 12, 22))
    assert result.results == ()
    assert provider.expiration_calls == []
