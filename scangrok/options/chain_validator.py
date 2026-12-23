"""Deterministic option-contract eligibility filters and ranking."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal

from scangrok.brokerage.options_models import OptionContractQuote


@dataclass(frozen=True)
class OptionEligibilityConfig:
    """Required option liquidity and delta thresholds."""

    min_open_interest: int = 100
    min_volume: int = 10
    max_bid_ask_spread_pct: Decimal = Decimal("0.15")
    min_abs_delta: Decimal = Decimal("0.30")
    max_abs_delta: Decimal = Decimal("0.70")

    def __post_init__(self) -> None:
        if (
            isinstance(self.min_open_interest, bool)
            or not isinstance(self.min_open_interest, int)
            or self.min_open_interest < 0
        ):
            raise ValueError("min_open_interest must be a non-negative integer.")
        if (
            isinstance(self.min_volume, bool)
            or not isinstance(self.min_volume, int)
            or self.min_volume < 0
        ):
            raise ValueError("min_volume must be a non-negative integer.")
        if not self.max_bid_ask_spread_pct.is_finite() or not (
            Decimal(0) < self.max_bid_ask_spread_pct <= Decimal(1)
        ):
            raise ValueError("max_bid_ask_spread_pct must be greater than 0 and at most 1.")
        if not (
            self.min_abs_delta.is_finite()
            and self.max_abs_delta.is_finite()
            and Decimal(0) < self.min_abs_delta <= self.max_abs_delta <= Decimal(1)
        ):
            raise ValueError("Absolute delta bounds must satisfy 0 < min <= max <= 1.")

    @classmethod
    def from_mapping(cls, values: Mapping[str, object]) -> OptionEligibilityConfig:
        """Build validated thresholds from the options YAML section."""
        try:
            return cls(
                min_open_interest=values.get("min_open_interest", 100),  # type: ignore[arg-type]
                min_volume=values.get("min_volume", 10),  # type: ignore[arg-type]
                max_bid_ask_spread_pct=Decimal(
                    str(values.get("max_bid_ask_spread_pct", "0.15"))
                ),
                min_abs_delta=Decimal(str(values.get("min_abs_delta", "0.30"))),
                max_abs_delta=Decimal(str(values.get("max_abs_delta", "0.70"))),
            )
        except (ValueError, TypeError, ArithmeticError) as exc:
            raise ValueError(f"Invalid options eligibility configuration: {exc}") from exc


@dataclass(frozen=True)
class RejectedOption:
    """A contract rejected with an actionable reason."""

    contract: OptionContractQuote
    reason: str


@dataclass(frozen=True)
class OptionSelectionResult:
    """Eligible contracts, ordered best-first, and rejected contracts."""

    eligible: tuple[OptionContractQuote, ...]
    rejected: tuple[RejectedOption, ...]


def _rejection_reason(
    contract: OptionContractQuote,
    config: OptionEligibilityConfig,
) -> str | None:
    if contract.strike is None or not contract.strike.is_finite() or contract.strike <= 0:
        return "Missing or invalid strike."
    if contract.bid is None or contract.ask is None:
        return "Missing bid or ask quote."
    if (
        not contract.bid.is_finite()
        or not contract.ask.is_finite()
        or contract.bid <= 0
        or contract.ask <= 0
        or contract.ask < contract.bid
    ):
        return "Invalid bid/ask market."
    if contract.volume is None:
        return "Volume unavailable; liquidity cannot be verified."
    if contract.volume < config.min_volume:
        return f"Volume {contract.volume} is below minimum {config.min_volume}."
    if contract.open_interest is None:
        return "Open interest unavailable; liquidity cannot be verified."
    if contract.open_interest < config.min_open_interest:
        return (
            f"Open interest {contract.open_interest} is below minimum "
            f"{config.min_open_interest}."
        )
    delta = contract.greeks.delta
    if delta is None:
        return "Delta unavailable; contract cannot be matched to the target range."
    abs_delta = abs(delta)
    if (
        not delta.is_finite()
        or abs_delta < config.min_abs_delta
        or abs_delta > config.max_abs_delta
    ):
        return (
            f"Absolute delta {abs_delta} is outside configured range "
            f"{config.min_abs_delta}-{config.max_abs_delta}."
        )
    midpoint = (contract.bid + contract.ask) / Decimal(2)
    spread_pct = (contract.ask - contract.bid) / midpoint
    if spread_pct > config.max_bid_ask_spread_pct:
        return (
            f"Bid/ask spread {spread_pct:.1%} exceeds maximum "
            f"{config.max_bid_ask_spread_pct:.1%}."
        )
    return None


def _rank_key(contract: OptionContractQuote) -> tuple[Decimal, Decimal, int, int, str]:
    """Prefer delta near 0.50, then tighter spreads and deeper liquidity."""
    delta = abs(contract.greeks.delta or Decimal(0))
    midpoint = ((contract.bid or Decimal(0)) + (contract.ask or Decimal(0))) / Decimal(2)
    spread_pct = (
        (contract.ask - contract.bid) / midpoint
        if contract.bid is not None and contract.ask is not None and midpoint > 0
        else Decimal(1)
    )
    return (
        abs(delta - Decimal("0.50")),
        spread_pct,
        -(contract.open_interest or 0),
        -(contract.volume or 0),
        contract.symbol,
    )


def select_eligible_contracts(
    contracts: Sequence[OptionContractQuote],
    *,
    option_type: str,
    config: OptionEligibilityConfig | None = None,
) -> OptionSelectionResult:
    """Filter one option side and rank passing contracts deterministically."""
    normalized_type = option_type.strip().upper()
    if normalized_type not in {"CALL", "PUT"}:
        raise ValueError("option_type must be CALL or PUT.")

    selected_config = config or OptionEligibilityConfig()
    eligible: list[OptionContractQuote] = []
    rejected: list[RejectedOption] = []

    for contract in contracts:
        if contract.option_type.upper() != normalized_type:
            rejected.append(
                RejectedOption(contract, f"Wrong option type; expected {normalized_type}.")
            )
            continue
        reason = _rejection_reason(contract, selected_config)
        if reason:
            rejected.append(RejectedOption(contract, reason))
        else:
            eligible.append(contract)

    eligible.sort(key=_rank_key)
    return OptionSelectionResult(tuple(eligible), tuple(rejected))
