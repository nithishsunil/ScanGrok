"""Validation and worst-case risk calculation for two-leg option verticals."""
from __future__ import annotations
import re
from decimal import Decimal, InvalidOperation
from typing import Any, Mapping

CONTRACT_MULTIPLIER = Decimal("100")
OPTION_SYMBOL = re.compile(r"^([A-Z0-9.]+)\s+(\d{6})([CP])(\d+(?:\.\d+)?)$")

class OrderValidationError(ValueError):
    """Raised when an order is not a supported defined-risk vertical."""

def _decimal(value: Any, name: str) -> Decimal:
    try:
        result = Decimal(str(value))
    except (InvalidOperation, ValueError) as exc:
        raise OrderValidationError(f"{name} must be numeric.") from exc
    if not result.is_finite():
        raise OrderValidationError(f"{name} must be finite.")
    return result

def validate_and_calculate_vertical_risk(raw_order: Mapping[str, Any]) -> tuple[dict[str, Any], Decimal]:
    """Validate a two-leg opening vertical and calculate max loss in dollars."""
    allowed_order_fields = {"risk_type", "OrderType", "LimitPrice", "TimeInForce", "Legs", "Route", "Quantity"}
    unknown_fields = set(raw_order) - allowed_order_fields
    if unknown_fields:
        raise OrderValidationError("Unsupported order fields: " + ", ".join(sorted(unknown_fields)))
    order = dict(raw_order)
    risk_type = str(order.pop("risk_type", "")).strip().upper()
    if risk_type not in {"DEBIT", "CREDIT"}:
        raise OrderValidationError("risk_type must be DEBIT or CREDIT.")
    if str(order.get("OrderType", "")).strip().lower() != "limit":
        raise OrderValidationError("Only limit orders are permitted.")
    tif = order.get("TimeInForce")
    if not isinstance(tif, Mapping) or set(tif) != {"Duration"} or str(tif.get("Duration", "")).upper() != "DAY":
        raise OrderValidationError("Only DAY time-in-force is permitted.")
    if str(order.get("Route", "Intelligent")) != "Intelligent":
        raise OrderValidationError("Only the Intelligent route is permitted.")
    legs = order.get("Legs")
    if not isinstance(legs, list) or len(legs) != 2:
        raise OrderValidationError("Only two-leg defined-risk vertical spreads are supported.")
    parsed = []
    for leg in legs:
        if not isinstance(leg, Mapping):
            raise OrderValidationError("Each option leg must be an object.")
        if set(leg) != {"Symbol", "Quantity", "TradeAction"}:
            raise OrderValidationError("Option legs may contain only Symbol, Quantity, and TradeAction.")
        match = OPTION_SYMBOL.fullmatch(str(leg.get("Symbol", "")).strip().upper())
        if not match:
            raise OrderValidationError("Option symbol must use ROOT YYMMDDCSTRIKE or ROOT YYMMDDPSTRIKE format.")
        action = str(leg.get("TradeAction", "")).replace("_", "").upper()
        if action not in {"BUYTOOPEN", "SELLTOOPEN"}:
            raise OrderValidationError("Vertical entries must use BuyToOpen and SellToOpen.")
        quantity = _decimal(leg.get("Quantity"), "leg Quantity")
        if quantity <= 0 or quantity != quantity.to_integral_value():
            raise OrderValidationError("Each leg Quantity must be a positive whole number.")
        parsed.append({"root": match.group(1), "expiry": match.group(2), "right": match.group(3),
                       "strike": _decimal(match.group(4), "option strike"),
                       "action": action, "quantity": quantity})
    first, second = parsed
    if first["root"] != second["root"] or first["expiry"] != second["expiry"]:
        raise OrderValidationError("Both legs must share the same underlying and expiration.")
    if first["right"] != second["right"]:
        raise OrderValidationError("Both legs must have the same option right.")
    if first["action"] == second["action"]:
        raise OrderValidationError("A vertical must contain one BuyToOpen and one SellToOpen leg.")
    if first["quantity"] != second["quantity"]:
        raise OrderValidationError("Both vertical legs must have equal quantities.")
    if first["strike"] == second["strike"]:
        raise OrderValidationError("Vertical strikes must be different.")
    buy_leg = first if first["action"] == "BUYTOOPEN" else second
    sell_leg = first if first["action"] == "SELLTOOPEN" else second
    if first["right"] == "C":
        inferred = "DEBIT" if buy_leg["strike"] < sell_leg["strike"] else "CREDIT"
    else:
        inferred = "DEBIT" if buy_leg["strike"] > sell_leg["strike"] else "CREDIT"
    if inferred != risk_type:
        raise OrderValidationError(f"Leg direction describes a {inferred.lower()} spread, not {risk_type.lower()}.")
    width = abs(first["strike"] - second["strike"])
    net_price = _decimal(order.get("LimitPrice"), "LimitPrice")
    if net_price <= 0 or net_price > width:
        raise OrderValidationError("LimitPrice must be positive and no greater than spread width.")
    quantity = first["quantity"]
    if "Quantity" in order and _decimal(order["Quantity"], "Quantity") != quantity:
        raise OrderValidationError("Order Quantity must match each leg Quantity.")
    order["Quantity"] = str(int(quantity))
    order.setdefault("Route", "Intelligent")
    max_loss = (net_price if risk_type == "DEBIT" else width - net_price) * CONTRACT_MULTIPLIER * quantity
    if max_loss <= 0:
        raise OrderValidationError("Calculated maximum loss must be greater than zero.")
    return order, max_loss
