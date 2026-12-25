"""Fail-closed risk limits for brokerage order eligibility.

Evaluates defined-risk option positions before any broker order preview or
submission. It does not submit, replace, or cancel orders.
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Iterable

ZERO = Decimal("0")


def _money(value: Decimal | int | float | str, field: str) -> Decimal:
    try:
        amount = Decimal(str(value))
    except (InvalidOperation, ValueError) as exc:
        raise ValueError(f"{field} must be a valid monetary amount.") from exc
    if not amount.is_finite():
        raise ValueError(f"{field} must be finite.")
    return amount


@dataclass(frozen=True)
class RiskLimits:
    """Hard dollar limits for a single trade and one trading session."""
    max_risk_per_trade: Decimal = Decimal("500")
    max_daily_loss: Decimal = Decimal("1250")

    def __post_init__(self) -> None:
        trade_limit = _money(self.max_risk_per_trade, "max_risk_per_trade")
        daily_limit = _money(self.max_daily_loss, "max_daily_loss")
        if trade_limit <= ZERO:
            raise ValueError("max_risk_per_trade must be greater than zero.")
        if daily_limit <= ZERO:
            raise ValueError("max_daily_loss must be greater than zero.")
        if trade_limit > daily_limit:
            raise ValueError("max_risk_per_trade cannot exceed max_daily_loss.")
        object.__setattr__(self, "max_risk_per_trade", trade_limit)
        object.__setattr__(self, "max_daily_loss", daily_limit)


@dataclass(frozen=True)
class RiskDecision:
    """Result of a pre-trade risk evaluation."""
    approved: bool
    reason: str
    proposed_risk: Decimal
    daily_risk_used: Decimal
    daily_risk_remaining: Decimal


class RiskLimitEngine:
    """Conservative, fail-closed risk checks for SIM order eligibility."""
    def __init__(self, limits: RiskLimits | None = None) -> None:
        self.limits = limits or RiskLimits()

    def evaluate_entry(
        self,
        *,
        proposed_max_loss: Decimal | int | float | str,
        realized_daily_pnl: Decimal | int | float | str,
        open_position_risks: Iterable[Decimal | int | float | str] = (),
        account_mode: str = "SIM",
        execution_enabled: bool = False,
    ) -> RiskDecision:
        """Evaluate a new defined-risk position without contacting a broker.

        Daily budget usage reserves realized daily losses plus the maximum
        remaining loss across currently open positions. Profits do not expand
        the configured daily loss budget.
        """
        proposed = _money(proposed_max_loss, "proposed_max_loss")
        realized_pnl = _money(realized_daily_pnl, "realized_daily_pnl")
        open_risks = [_money(v, "open_position_risk") for v in open_position_risks]
        if proposed <= ZERO:
            raise ValueError("proposed_max_loss must be greater than zero.")
        if any(value < ZERO for value in open_risks):
            raise ValueError("open_position_risks cannot contain negative values.")

        realized_loss = max(ZERO, -realized_pnl)
        used = realized_loss + sum(open_risks, ZERO)
        remaining = max(ZERO, self.limits.max_daily_loss - used)

        def reject(reason: str) -> RiskDecision:
            return RiskDecision(False, reason, proposed, used, remaining)

        if account_mode.strip().upper() != "SIM":
            return reject("Only TradeStation SIM account mode is permitted.")
        if not execution_enabled:
            return reject("Order execution is disabled by configuration.")
        if proposed > self.limits.max_risk_per_trade:
            return reject(
                f"Trade risk ${proposed} exceeds the ${self.limits.max_risk_per_trade} "
                "per-trade limit."
            )
        if used >= self.limits.max_daily_loss:
            return reject("Daily risk budget is exhausted; new entries are blocked.")
        if proposed > remaining:
            return reject(
                f"Trade risk ${proposed} exceeds remaining daily risk budget "
                f"${remaining}."
            )
        return RiskDecision(
            True, "Approved by configured SIM risk limits.", proposed, used, remaining
        )
