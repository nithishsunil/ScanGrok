"""Select defined-risk option structures for technically qualified setups.

Long options are not assigned a reward/risk ratio without an explicit exit
target or option-pricing model. This implementation evaluates debit spreads.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import date
from decimal import Decimal
from typing import Protocol

from scangrok.brokerage.options_models import OptionChain, OptionContractQuote
from scangrok.options.chain_validator import (
    OptionEligibilityConfig,
    RejectedOption,
    select_eligible_contracts,
)
from scangrok.scanner.dual_style_engine import Direction, SetupResult, SetupStatus


class OptionsChainProvider(Protocol):
    def get_expirations(self, symbol: str, *, instrument_type: str = "EQUITY") -> list[str]: ...
    def get_chain(self, symbol: str, expiration_date: str, *, instrument_type: str = "EQUITY") -> OptionChain: ...


@dataclass(frozen=True)
class DebitSpreadCandidate:
    underlying: str
    expiration_date: str
    option_type: str
    long_leg: OptionContractQuote
    short_leg: OptionContractQuote
    width: Decimal
    net_debit: Decimal
    max_loss: Decimal
    max_profit: Decimal
    reward_risk_ratio: Decimal
    meets_minimum_reward_risk: bool


@dataclass(frozen=True)
class OptionStrategyResult:
    setup: SetupResult
    expiration_date: str | None
    selected_spread: DebitSpreadCandidate | None
    best_reward_risk_ratio: Decimal | None
    rejected_contracts: tuple[RejectedOption, ...]
    reason: str


@dataclass(frozen=True)
class QualifiedOptionsBatch:
    results: tuple[OptionStrategyResult, ...]
    errors: Mapping[str, str]


def _setup_key(setup: SetupResult) -> str:
    return f"{setup.ticker}_{setup.style.value}_{setup.direction.value}"


def _nearest_expiration(expirations: Sequence[str], as_of_date: date) -> str | None:
    valid_dates: list[date] = []
    for value in expirations:
        try:
            expiration = date.fromisoformat(value)
        except (TypeError, ValueError):
            continue
        if expiration >= as_of_date:
            valid_dates.append(expiration)
    return min(valid_dates).isoformat() if valid_dates else None


def _spread_candidates(
    setup: SetupResult,
    chain: OptionChain,
    config: OptionEligibilityConfig,
    min_reward_risk_ratio: Decimal,
) -> tuple[list[DebitSpreadCandidate], tuple[RejectedOption, ...]]:
    option_type = "CALL" if setup.direction == Direction.BULLISH else "PUT"
    contracts = chain.calls if option_type == "CALL" else chain.puts
    long_selection = select_eligible_contracts(
        contracts, option_type=option_type, config=config
    )
    # A vertical's short leg is normally farther OTM and can have a lower
    # delta than the long-leg entry filter. Keep its liquidity/spread checks,
    # but allow delta down to 0.05 before enforcing short_delta < long_delta.
    short_config = replace(config, min_abs_delta=Decimal("0.05"))
    short_selection = select_eligible_contracts(
        contracts, option_type=option_type, config=short_config
    )
    expected_sign = Decimal(1) if option_type == "CALL" else Decimal(-1)
    directional_longs = [
        contract for contract in long_selection.eligible
        if contract.greeks.delta is not None and contract.greeks.delta * expected_sign > 0
    ]
    directional_shorts = [
        contract for contract in short_selection.eligible
        if contract.greeks.delta is not None and contract.greeks.delta * expected_sign > 0
    ]
    rejected = list(short_selection.rejected)
    rejected.extend(
        RejectedOption(
            contract,
            f"Delta sign does not agree with {setup.direction.value.lower()} direction.",
        )
        for contract in short_selection.eligible
        if contract not in directional_shorts
    )

    candidates: list[DebitSpreadCandidate] = []
    for long_leg in directional_longs:
        if long_leg.ask is None or long_leg.strike is None:
            continue
        for short_leg in directional_shorts:
            if short_leg.symbol == long_leg.symbol or short_leg.bid is None or short_leg.strike is None:
                continue
            long_delta = abs(long_leg.greeks.delta or Decimal(0))
            short_delta = abs(short_leg.greeks.delta or Decimal(0))
            if short_delta >= long_delta:
                continue
            width = (
                short_leg.strike - long_leg.strike
                if option_type == "CALL"
                else long_leg.strike - short_leg.strike
            )
            if width <= 0:
                continue
            net_debit = long_leg.ask - short_leg.bid
            if net_debit <= 0 or net_debit >= width:
                continue
            max_loss = net_debit * Decimal(100)
            max_profit = (width - net_debit) * Decimal(100)
            ratio = max_profit / max_loss
            candidates.append(DebitSpreadCandidate(
                underlying=setup.ticker,
                expiration_date=chain.expiration_date,
                option_type=option_type,
                long_leg=long_leg,
                short_leg=short_leg,
                width=width,
                net_debit=net_debit,
                max_loss=max_loss,
                max_profit=max_profit,
                reward_risk_ratio=ratio,
                meets_minimum_reward_risk=ratio >= min_reward_risk_ratio,
            ))
    candidates.sort(key=lambda item: (
        -item.reward_risk_ratio,
        item.net_debit,
        abs(abs(item.long_leg.greeks.delta or Decimal(0)) - Decimal("0.50")),
        item.long_leg.symbol,
        item.short_leg.symbol,
    ))
    return candidates, tuple(rejected)


def evaluate_setup_chain(
    setup: SetupResult,
    chain: OptionChain,
    *,
    config: OptionEligibilityConfig | None = None,
    min_reward_risk_ratio: Decimal = Decimal("1.5"),
    max_risk_per_trade: Decimal = Decimal("500"),
) -> OptionStrategyResult:
    """Evaluate debit spreads for one qualified setup and supplied chain."""
    if setup.status != SetupStatus.QUALIFIED:
        return OptionStrategyResult(
            setup, chain.expiration_date, None, None, (),
            "Options evaluation skipped: technical setup is not QUALIFIED.",
        )
    if (
        not isinstance(min_reward_risk_ratio, Decimal)
        or not min_reward_risk_ratio.is_finite()
        or min_reward_risk_ratio <= 0
    ):
        raise ValueError("min_reward_risk_ratio must be a finite positive Decimal.")

    if (not isinstance(max_risk_per_trade, Decimal) or not max_risk_per_trade.is_finite() or max_risk_per_trade <= 0):
        raise ValueError("max_risk_per_trade must be a finite positive Decimal.")

    candidates, rejected = _spread_candidates(
        setup, chain, config or OptionEligibilityConfig(), min_reward_risk_ratio
    )
    if not candidates:
        return OptionStrategyResult(
            setup, chain.expiration_date, None, None, rejected,
            "No valid debit spread could be constructed from eligible contracts.",
        )
    best = candidates[0]
    within_risk = [item for item in candidates if item.max_loss <= max_risk_per_trade]
    qualified = next((item for item in within_risk if item.meets_minimum_reward_risk), None)
    if qualified is None:
        if not within_risk:
            lowest_loss = min(item.max_loss for item in candidates)
            reason = (
                f"No debit spread fits the configured ${max_risk_per_trade} per-trade risk limit; "
                f"lowest candidate maximum loss is ${lowest_loss}."
            )
            return OptionStrategyResult(setup, chain.expiration_date, None, best.reward_risk_ratio, rejected, reason)
        best_allowed = max(item.reward_risk_ratio for item in within_risk)
        reason = (
            f"No debit spread within the configured ${max_risk_per_trade} per-trade risk limit "
            f"meets the minimum {min_reward_risk_ratio}:1 reward/risk requirement."
        )
        return OptionStrategyResult(setup, chain.expiration_date, None, best_allowed, rejected, reason)
    return OptionStrategyResult(
        setup, chain.expiration_date, qualified, best.reward_risk_ratio, rejected,
        "Selected the highest-ranked debit spread meeting the reward/risk threshold.",
    )


def evaluate_qualified_setups(
    setups: Sequence[SetupResult],
    provider: OptionsChainProvider,
    *,
    config: OptionEligibilityConfig | None = None,
    min_reward_risk_ratio: Decimal = Decimal("1.5"),
    max_risk_per_trade: Decimal = Decimal("500"),
    as_of_date: date | None = None,
    instrument_type: str = "EQUITY",
) -> QualifiedOptionsBatch:
    """Fetch chains once per ticker and evaluate only QUALIFIED setups."""
    if isinstance(setups, (str, bytes)) or not isinstance(setups, Sequence):
        raise TypeError("setups must be a sequence of SetupResult values.")
    if not isinstance(instrument_type, str) or instrument_type.upper() not in {"EQUITY", "INDEX"}:
        raise ValueError("instrument_type must be EQUITY or INDEX.")
    if (
        not isinstance(min_reward_risk_ratio, Decimal)
        or not min_reward_risk_ratio.is_finite()
        or min_reward_risk_ratio <= 0
    ):
        raise ValueError("min_reward_risk_ratio must be a finite positive Decimal.")

    evaluation_date = as_of_date or date.today()
    expiration_cache: dict[str, str | None] = {}
    chain_cache: dict[tuple[str, str], OptionChain] = {}
    results: list[OptionStrategyResult] = []
    errors: dict[str, str] = {}

    for setup in setups:
        if not isinstance(setup, SetupResult):
            raise TypeError("Every setup must be a SetupResult.")
        if setup.status != SetupStatus.QUALIFIED:
            continue
        ticker = setup.ticker.strip().upper()
        key = _setup_key(setup)
        try:
            if ticker not in expiration_cache:
                expirations = provider.get_expirations(ticker, instrument_type=instrument_type.upper())
                expiration_cache[ticker] = _nearest_expiration(expirations, evaluation_date)
            expiration = expiration_cache[ticker]
            if expiration is None:
                results.append(OptionStrategyResult(
                    setup, None, None, None, (),
                    "Public returned no valid expiration on or after the evaluation date.",
                ))
                continue
            cache_key = (ticker, expiration)
            if cache_key not in chain_cache:
                chain_cache[cache_key] = provider.get_chain(
                    ticker, expiration, instrument_type=instrument_type.upper()
                )
            results.append(evaluate_setup_chain(
                setup, chain_cache[cache_key], config=config,
                min_reward_risk_ratio=min_reward_risk_ratio,
                max_risk_per_trade=max_risk_per_trade,
            ))
        except (RuntimeError, ValueError, TypeError) as exc:  # isolate data/provider failures
            errors[key] = str(exc)
    return QualifiedOptionsBatch(tuple(results), errors)
