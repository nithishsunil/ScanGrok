"""Hard pre-trade and daily loss limits for ScanGrok execution workflows.

This module is deliberately provider-neutral. It performs no broker calls and
must be invoked by the execution layer before any order preview or submission.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import TypeAlias

Money: TypeAlias = Decimal


def _money(value: Decimal | int | str, field: str) -> Decimal:
    """Normalize a monetary input without introducing binary-float errors."""
    if isinstance(value, float):
        raise TypeError(f"{field} must be Decimal, int, or str; float is not accepted.")
    amount = Decimal(value)
    if not amount.is_finite():
        raise ValueError(f"{field} must be finite.")
    return amount


@dataclass(frozen=True)
class RiskLimits:
    """Maximum permitted loss exposure for one trade and one trading day."""

    max_loss_per_trade: Money = Decimal("500")
    max_daily_loss: Money = Decimal("1250")

    def __post_init__(self) -> None:
        per_trade = _money(self.max_loss_per_trade, "max_loss_per_trade")
        daily = _money(self.max_daily_loss, "max_daily_loss")
        if per_trade <= 0 or daily <= 0:
            raise ValueError("Risk limits must be greater than zero.")
        if per_trade > daily:
            raise ValueError("max_loss_per_trade cannot exceed max_daily_loss.")
        object.__setattr__(self, "max_loss_per_trade", per_trade)
        object.__setattr__(self, "max_daily_loss", daily)


@dataclass(frozen=True)
class RiskAssessment:
    """Explainable result of a proposed trade's risk-limit evaluation."""

    approved: bool
    reason: str
    proposed_trade_risk: Money
    realized_loss: Money
    open_position_risk: Money
    projected_daily_exposure: Money
    remaining_daily_budget: Money


def assess_trade(
    proposed_trade_risk: Decimal | int | str,
    *,
    realized_loss: Decimal | int | str = Decimal("0"),
    open_position_risk: Decimal | int | str = Decimal("0"),
    limits: RiskLimits | None = None,
) -> RiskAssessment:
    """Check a trade against per-trade and aggregate daily loss limits.

    Daily exposure is calculated conservatively as realized losses plus the
    maximum remaining risk of open positions plus the proposed trade's risk.
    Profits do not replenish the daily loss budget.
    """
    active_limits = limits or RiskLimits()
    proposed = _money(proposed_trade_risk, "proposed_trade_risk")
    realized = _money(realized_loss, "realized_loss")
    open_risk = _money(open_position_risk, "open_position_risk")

    if proposed < 0 or realized < 0 or open_risk < 0:
        raise ValueError("Risk and loss inputs cannot be negative.")

    current_exposure = realized + open_risk
    projected = current_exposure + proposed
    remaining = max(Decimal("0"), active_limits.max_daily_loss - current_exposure)

    if proposed == 0:
        approved, reason = False, "Proposed trade risk must be greater than zero."
    elif proposed > active_limits.max_loss_per_trade:
        approved, reason = (
            False,
            f"Trade risk ${proposed} exceeds the per-trade limit "
            f"${active_limits.max_loss_per_trade}.",
        )
    elif current_exposure >= active_limits.max_daily_loss:
        approved, reason = (
            False,
            f"Daily loss limit ${active_limits.max_daily_loss} is already reached.",
        )
    elif projected > active_limits.max_daily_loss:
        approved, reason = (
            False,
            f"Projected daily exposure ${projected} exceeds the daily limit "
            f"${active_limits.max_daily_loss}.",
        )
    else:
        approved, reason = True, "Trade is within configured risk limits."

    return RiskAssessment(
        approved=approved,
        reason=reason,
        proposed_trade_risk=proposed,
        realized_loss=realized,
        open_position_risk=open_risk,
        projected_daily_exposure=projected,
        remaining_daily_budget=remaining,
    )
