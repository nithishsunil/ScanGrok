import numpy as np
import pandas as pd

from scangrok.scanner.strategy_policy import (
    classify_market_regime,
    evaluate_strategy_policy,
)


def make_daily(regime):
    if regime == "BULLISH":
        close = np.linspace(80.0, 120.0, 80)
    elif regime == "BEARISH":
        close = np.linspace(120.0, 80.0, 80)
    else:
        close = 100.0 + np.sin(np.arange(80) / 2.0) * 0.2
    return pd.DataFrame({"high": close + 0.5, "low": close - 0.5, "close": close})


def test_classifies_bullish_and_bearish_trends():
    assert classify_market_regime(make_daily("BULLISH"))["regime"] == "BULLISH"
    assert classify_market_regime(make_daily("BEARISH"))["regime"] == "BEARISH"


def test_strong_trend_blocks_iron_condor_and_iron_butterfly():
    policy = evaluate_strategy_policy(
        make_daily("BULLISH"), make_daily("BULLISH"), "BULLISH"
    )
    assert policy["status"] == "APPROVED_DIRECTIONAL"
    assert "BULL_CALL_DEBIT_SPREAD" in policy["allowed_strategies"]
    assert "IRON_CONDOR" in policy["blocked_strategies"]
    assert "IRON_BUTTERFLY" in policy["blocked_strategies"]


def test_both_range_bound_allow_neutral_defined_risk_strategies():
    policy = evaluate_strategy_policy(
        make_daily("RANGE"), make_daily("RANGE"), "BULLISH"
    )
    assert policy["status"] == "APPROVED_NEUTRAL"
    assert "IRON_CONDOR" in policy["allowed_strategies"]
    assert "IRON_BUTTERFLY" in policy["allowed_strategies"]
    assert "IRON_CONDOR" not in policy["blocked_strategies"]
    assert "IRON_BUTTERFLY" not in policy["blocked_strategies"]


def test_conflicting_spy_and_stock_trends_block_all_strategies():
    policy = evaluate_strategy_policy(
        make_daily("BULLISH"), make_daily("BEARISH"), "BEARISH"
    )
    assert policy["status"] == "WAIT"
    assert policy["allowed_strategies"] == []


def test_missing_spy_data_fails_closed():
    policy = evaluate_strategy_policy(None, make_daily("BULLISH"), "BULLISH")
    assert policy["status"] == "PENDING_MARKET_REGIME"
    assert policy["allowed_strategies"] == []


def test_neutral_policy_marks_directional_structures_blocked_and_engine_pending():
    policy = evaluate_strategy_policy(
        make_daily("RANGE"), make_daily("RANGE"), "BULLISH"
    )
    assert "BULL_CALL_DEBIT_SPREAD" in policy["blocked_strategies"]
    assert "IRON_CONDOR" in policy["allowed_strategies"]
    assert "IRON_CONDOR" in policy["pending_engine_strategies"]
    assert "IRON_BUTTERFLY" in policy["pending_engine_strategies"]
