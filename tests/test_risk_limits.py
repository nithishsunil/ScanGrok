"""Tests for fail-closed brokerage risk limits."""
from decimal import Decimal
import pytest
from scangrok.risk.limits import RiskLimitEngine, RiskLimits


def test_defaults_match_configured_user_limits():
    limits = RiskLimits()
    assert limits.max_risk_per_trade == Decimal("500")
    assert limits.max_daily_loss == Decimal("1250")


def test_approves_trade_within_limits_when_sim_execution_enabled():
    decision = RiskLimitEngine().evaluate_entry(
        proposed_max_loss="500", realized_daily_pnl="0", execution_enabled=True
    )
    assert decision.approved is True
    assert decision.daily_risk_remaining == Decimal("1250")


def test_rejects_trade_above_per_trade_limit():
    decision = RiskLimitEngine().evaluate_entry(
        proposed_max_loss="500.01", realized_daily_pnl="0", execution_enabled=True
    )
    assert decision.approved is False
    assert "per-trade limit" in decision.reason


def test_reserves_open_position_risk_against_daily_budget():
    decision = RiskLimitEngine().evaluate_entry(
        proposed_max_loss="300", realized_daily_pnl="-250",
        open_position_risks=["500", "200"], execution_enabled=True
    )
    assert decision.approved is True
    assert decision.daily_risk_used == Decimal("950")
    assert decision.daily_risk_remaining == Decimal("300")


def test_rejects_trade_that_exceeds_remaining_daily_budget():
    decision = RiskLimitEngine().evaluate_entry(
        proposed_max_loss="301", realized_daily_pnl="-250",
        open_position_risks=["500", "200"], execution_enabled=True
    )
    assert decision.approved is False
    assert "remaining daily risk budget" in decision.reason


def test_blocks_new_entries_when_daily_budget_is_exhausted():
    decision = RiskLimitEngine().evaluate_entry(
        proposed_max_loss="100", realized_daily_pnl="-750",
        open_position_risks=["500"], execution_enabled=True
    )
    assert decision.approved is False
    assert "exhausted" in decision.reason


def test_positive_realized_pnl_does_not_expand_daily_budget():
    decision = RiskLimitEngine().evaluate_entry(
        proposed_max_loss="500", realized_daily_pnl="1000",
        open_position_risks=["750"], execution_enabled=True
    )
    assert decision.approved is True
    assert decision.daily_risk_remaining == Decimal("500")


def test_rejects_live_account_even_if_execution_enabled():
    decision = RiskLimitEngine().evaluate_entry(
        proposed_max_loss="100", realized_daily_pnl="0",
        account_mode="LIVE", execution_enabled=True
    )
    assert decision.approved is False
    assert "SIM" in decision.reason


def test_execution_is_disabled_by_default():
    decision = RiskLimitEngine().evaluate_entry(
        proposed_max_loss="100", realized_daily_pnl="0"
    )
    assert decision.approved is False
    assert "disabled" in decision.reason


@pytest.mark.parametrize("amount", ["0", "-1", "NaN", "Infinity"])
def test_rejects_invalid_proposed_risk(amount):
    with pytest.raises(ValueError):
        RiskLimitEngine().evaluate_entry(
            proposed_max_loss=amount, realized_daily_pnl="0", execution_enabled=True
        )


def test_rejects_invalid_limit_relationship():
    with pytest.raises(ValueError, match="cannot exceed"):
        RiskLimits(
            max_risk_per_trade=Decimal("1300"), max_daily_loss=Decimal("1250")
        )
