"""Preview or submit a manually approved defined-risk vertical in TradeStation SIM."""
from __future__ import annotations
import argparse
import json
import os
import sys
from decimal import Decimal
from pathlib import Path
from uuid import uuid4
import yaml
from scangrok.brokerage.order_risk import validate_and_calculate_vertical_risk
from scangrok.brokerage.tradestation_sim import TradeStationSimClient
from scangrok.risk.limits import RiskLimitEngine, RiskLimits

def risk_state() -> tuple[Decimal, list[Decimal]]:
    realized = Decimal(os.environ.get("REALIZED_DAILY_PNL", "").strip())
    try:
        risks = json.loads(os.environ.get("OPEN_POSITION_RISKS_JSON", ""))
    except json.JSONDecodeError as exc:
        raise ValueError("OPEN_POSITION_RISKS_JSON must be a JSON array.") from exc
    if not isinstance(risks, list):
        raise ValueError("OPEN_POSITION_RISKS_JSON must be a JSON array of dollar risks.")
    return realized, [Decimal(str(value)) for value in risks]

def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("preview", "submit"), required=True)
    parser.add_argument("--settings", default="config/settings.yaml")
    parser.add_argument("--input", default="order-input.json")
    parser.add_argument("--artifact", default="sim-order-preview.json")
    args = parser.parse_args()
    try:
        settings = yaml.safe_load(Path(args.settings).read_text(encoding="utf-8"))
        brokerage = settings.get("brokerage", {})
        if str(brokerage.get("account_mode", "")).upper() != "SIM":
            raise ValueError("Only brokerage.account_mode=SIM is permitted.")
        raw = json.loads(Path(args.input).read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("Order input must be a JSON object.")
        order, max_loss = validate_and_calculate_vertical_risk(raw)
        limits = brokerage.get("risk_limits", {})
        engine = RiskLimitEngine(RiskLimits(
            max_risk_per_trade=Decimal(str(limits.get("max_risk_per_trade", 500))),
            max_daily_loss=Decimal(str(limits.get("max_daily_loss", 1250)))))
        realized, open_risks = risk_state()
        enabled = bool(brokerage.get("execution_enabled", False))
        if args.mode == "submit" and not enabled:
            raise ValueError("SIM order submission is disabled by brokerage.execution_enabled.")
        decision = engine.evaluate_entry(
            proposed_max_loss=max_loss, realized_daily_pnl=realized,
            open_position_risks=open_risks, account_mode="SIM",
            execution_enabled=(enabled if args.mode == "submit" else True))
        if not decision.approved:
            raise ValueError(f"Risk check rejected order: {decision.reason}")
        client = TradeStationSimClient.from_env()
        if args.mode == "preview":
            confirm_id = uuid4().hex[:22]
            preview = client.preview_order(order, order_confirm_id=confirm_id)
            artifact = {
                "order": order, "order_confirm_id": confirm_id, "max_loss": str(max_loss),
                "risk_type": str(raw["risk_type"]).upper(),
                "risk_decision": {"approved": decision.approved, "reason": decision.reason,
                                  "daily_risk_used": str(decision.daily_risk_used),
                                  "daily_risk_remaining": str(decision.daily_risk_remaining)},
                "broker_preview": preview}
            Path(args.artifact).write_text(json.dumps(artifact, indent=2), encoding="utf-8")
            print(f"SIM order preview completed. Estimated max loss: USD {max_loss}.")
            print(f"OrderConfirmId: {confirm_id}")
            print("No order was placed.")
        else:
            artifact = json.loads(Path(args.artifact).read_text(encoding="utf-8"))
            if artifact.get("order") != order or artifact.get("max_loss") != str(max_loss):
                raise ValueError("Submit order or risk differs from the reviewed preview artifact.")
            if artifact.get("risk_type") != str(raw["risk_type"]).upper():
                raise ValueError("Spread risk type differs from the reviewed preview artifact.")
            confirm_id = str(artifact.get("order_confirm_id", ""))
            result = client.place_order(order, order_confirm_id=confirm_id)
            print("TradeStation accepted the SIM order request.")
            print(json.dumps(result, separators=(",", ":")))
            print("Reconcile the SIM order list for final status and fills.")
    except Exception as exc:
        print(f"SIM order workflow failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
