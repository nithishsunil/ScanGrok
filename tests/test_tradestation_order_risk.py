from decimal import Decimal
import pytest
from scangrok.brokerage.order_risk import OrderValidationError, validate_and_calculate_vertical_risk

def vertical(kind="DEBIT", limit="1.25", right="C", buy="200", sell="205"):
    return {"risk_type": kind, "OrderType": "Limit", "LimitPrice": limit,
            "TimeInForce": {"Duration": "DAY"},
            "Legs": [{"Symbol": f"AAPL 261218{right}{buy}", "Quantity": "2", "TradeAction": "BuyToOpen"},
                     {"Symbol": f"AAPL 261218{right}{sell}", "Quantity": "2", "TradeAction": "SellToOpen"}]}

def test_debit_call_risk_and_broker_payload():
    order, risk = validate_and_calculate_vertical_risk(vertical())
    assert risk == Decimal("250")
    assert "risk_type" not in order and order["Quantity"] == "2"
    assert order["Route"] == "Intelligent"

def test_credit_call_risk():
    _, risk = validate_and_calculate_vertical_risk(vertical("CREDIT", "1.25", "C", "205", "200"))
    assert risk == Decimal("750")

def test_debit_put_risk():
    _, risk = validate_and_calculate_vertical_risk(vertical("DEBIT", "1.25", "P", "205", "200"))
    assert risk == Decimal("250")

def test_credit_put_risk():
    _, risk = validate_and_calculate_vertical_risk(vertical("CREDIT", "1.25", "P", "200", "205"))
    assert risk == Decimal("750")

@pytest.mark.parametrize("mutate", [
    lambda o: o.update({"risk_type": "IRON_CONDOR"}),
    lambda o: o.update({"OrderType": "Market"}),
    lambda o: o.update({"TimeInForce": {"Duration": "GTC"}}),
    lambda o: o["Legs"].append(o["Legs"][0]),
    lambda o: o["Legs"][1].update({"TradeAction": "SellToClose"}),
    lambda o: o["Legs"][1].update({"Quantity": "1"}),
    lambda o: o["Legs"][1].update({"Symbol": "MSFT 261218C205"}),
])
def test_unsupported_orders_rejected(mutate):
    order = vertical()
    mutate(order)
    with pytest.raises(OrderValidationError):
        validate_and_calculate_vertical_risk(order)

def test_wrong_credit_debit_direction_rejected():
    with pytest.raises(OrderValidationError, match="describes a debit"):
        validate_and_calculate_vertical_risk(vertical("CREDIT"))

def test_limit_price_cannot_exceed_width():
    with pytest.raises(OrderValidationError, match="no greater"):
        validate_and_calculate_vertical_risk(vertical("DEBIT", "5.01"))

def test_unsupported_order_metadata_is_rejected():
    order = vertical()
    order["OSOs"] = []
    with pytest.raises(OrderValidationError, match="Unsupported order fields"):
        validate_and_calculate_vertical_risk(order)
