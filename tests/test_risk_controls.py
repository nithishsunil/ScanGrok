"""Tests for ScanGrok's hard risk controls."""

from decimal import Decimal

import pytest

from scangrok.risk.risk_controls import RiskLimits, assess_trade


def test_defaults_match_user_limits():
    limits = RiskLimits()
    assert limits.max_loss_per_trade == Decimal("500")
    assert limits.max_daily_loss == Decimal("1250")


def test_trade_at_per_trade_limit_is_approved():
    result = assess_trade("500")
    assert result.approved is True
    assert result.projected_daily_exposure == Decimal("500")


def test_trade_over_per_trade_limit_is_rejected():
    result = assess_trade("500.01")
    assert result.approved is False
    assert "per-trade limit" in result.reason


def test_daily_budget_includes_realized_losses_and_open_risk():
    result = assess_trade(
        "300",
        realized_loss="400",
        open_position_risk="500",
    )
    assert result.approved is True
    assert result.projected_daily_exposure == Decimal("1200")
    assert result.remaining_daily_budget == Decimal("350")


def test_trade_that_would_exceed_daily_limit_is_rejected():
    result = assess_trade(
        "400",
        realized_loss="400",
        open_position_risk="500",
    )
    assert result.approved is False
    assert "daily limit" in result.reason


def test_daily_limit_is_a_hard_stop_when_already_reached():
    result = assess_trade("1", realized_loss="1250")
    assert result.approved is False
    assert "already reached" in result.reason


def test_exact_daily_limit_can_be_used_but_no_more():
    result = assess_trade(
        "350",
        realized_loss="400",
        open_position_risk="500",
    )
    assert result.approved is True
    assert result.projected_daily_exposure == Decimal("1250")


@pytest.mark.parametrize(
    ("trade_risk", "realized_loss", "open_risk"),
    [("-1", "0", "0"), ("1", "-1", "0"), ("1", "0", "-1")],
)
def test_negative_risk_inputs_are_rejected(trade_risk, realized_loss, open_risk):
    with pytest.raises(ValueError, match="cannot be negative"):
        assess_trade(
            trade_risk,
            realized_loss=realized_loss,
            open_position_risk=open_risk,
        )


def test_float_inputs_are_rejected_to_avoid_binary_rounding():
    with pytest.raises(TypeError, match="float is not accepted"):
        assess_trade(125.50)


def test_invalid_limits_are_rejected():
    with pytest.raises(ValueError, match="cannot exceed"):
        RiskLimits(
            max_loss_per_trade=Decimal("1300"),
            max_daily_loss=Decimal("1250"),
        )
