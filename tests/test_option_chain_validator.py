"""Tests for deterministic option-chain eligibility and ranking."""

from dataclasses import replace
from decimal import Decimal

import pytest

from scangrok.brokerage.options_models import OptionContractQuote, OptionGreeks
from scangrok.options.chain_validator import (
    OptionEligibilityConfig,
    select_eligible_contracts,
)


def make_contract(
    symbol="AAPL261225C00200000",
    *,
    option_type="CALL",
    bid="3.20",
    ask="3.30",
    volume=100,
    open_interest=500,
    delta="0.50",
):
    return OptionContractQuote(
        symbol=symbol,
        underlying="AAPL",
        expiration_date="2026-12-25",
        option_type=option_type,
        strike=Decimal(200),
        bid=Decimal(bid) if bid is not None else None,
        ask=Decimal(ask) if ask is not None else None,
        last=None,
        mid_price=None,
        bid_size=None,
        ask_size=None,
        volume=volume,
        open_interest=open_interest,
        last_timestamp=None,
        outcome=None,
        greeks=OptionGreeks(
            delta=Decimal(delta) if delta is not None else None
        ),
    )


def test_liquid_contract_inside_thresholds_is_eligible():
    result = select_eligible_contracts([make_contract()], option_type="CALL")
    assert len(result.eligible) == 1
    assert result.rejected == ()


@pytest.mark.parametrize(
    ("updates", "reason"),
    [
        ({"volume": None}, "Volume unavailable"),
        ({"volume": 9}, "below minimum 10"),
        ({"open_interest": None}, "Open interest unavailable"),
        ({"open_interest": 99}, "below minimum 100"),
        ({"bid": None}, "Missing bid or ask"),
        ({"ask": None}, "Missing bid or ask"),
        ({"delta": None}, "Delta unavailable"),
        ({"delta": "0.20"}, "outside configured range"),
        ({"delta": "0.80"}, "outside configured range"),
        ({"ask": "4.00"}, "exceeds maximum 15.0%"),
    ],
)
def test_contract_fails_closed_with_specific_reason(updates, reason):
    item = make_contract()
    if "delta" in updates:
        item = replace(
            item,
            greeks=OptionGreeks(
                delta=Decimal(updates["delta"])
                if updates["delta"] is not None else None
            ),
        )
        updates = {key: value for key, value in updates.items() if key != "delta"}
    if "bid" in updates and updates["bid"] is not None:
        updates["bid"] = Decimal(updates["bid"])
    if "ask" in updates and updates["ask"] is not None:
        updates["ask"] = Decimal(updates["ask"])
    item = replace(item, **updates)
    result = select_eligible_contracts([item], option_type="CALL")
    assert result.eligible == ()
    assert reason in result.rejected[0].reason


def test_wrong_option_type_is_rejected():
    result = select_eligible_contracts(
        [make_contract(option_type="PUT")], option_type="CALL"
    )
    assert result.eligible == ()
    assert "Wrong option type" in result.rejected[0].reason


def test_invalid_bid_ask_market_is_rejected():
    result = select_eligible_contracts(
        [make_contract(bid="3.50", ask="3.40")], option_type="CALL"
    )
    assert "Invalid bid/ask market" in result.rejected[0].reason


def test_candidates_rank_by_delta_then_spread_then_liquidity():
    near_atm = make_contract("AAPL_NEAR_ATM")
    wider = make_contract("AAPL_WIDER", bid="3.00", ask="3.40")
    off_center = make_contract("AAPL_OFF_CENTER", delta="0.60")
    result = select_eligible_contracts(
        [off_center, wider, near_atm], option_type="CALL"
    )
    assert [item.symbol for item in result.eligible] == [
        "AAPL_NEAR_ATM",
        "AAPL_WIDER",
        "AAPL_OFF_CENTER",
    ]


def test_custom_thresholds_are_applied():
    config = OptionEligibilityConfig.from_mapping(
        {
            "min_open_interest": 250,
            "min_volume": 50,
            "max_bid_ask_spread_pct": "0.10",
            "min_abs_delta": "0.40",
            "max_abs_delta": "0.60",
        }
    )
    result = select_eligible_contracts(
        [make_contract()], option_type="CALL", config=config
    )
    assert len(result.eligible) == 1


@pytest.mark.parametrize(
    "values",
    [
        {"min_volume": -1},
        {"min_open_interest": -1},
        {"max_bid_ask_spread_pct": "0"},
        {"max_bid_ask_spread_pct": "1.1"},
        {"min_abs_delta": "0.8", "max_abs_delta": "0.7"},
    ],
)
def test_invalid_configuration_is_rejected(values):
    with pytest.raises(ValueError):
        OptionEligibilityConfig.from_mapping(values)


def test_invalid_option_type_is_rejected():
    with pytest.raises(ValueError, match="CALL or PUT"):
        select_eligible_contracts([make_contract()], option_type="STOCK")


def test_non_finite_bid_is_rejected_without_decimal_comparison_error():
    contract = make_contract()
    invalid = replace(contract, bid=Decimal("NaN"))
    result = select_eligible_contracts([invalid], option_type="CALL")
    assert result.eligible == ()
    assert result.rejected[0].reason == "Invalid bid/ask market."
