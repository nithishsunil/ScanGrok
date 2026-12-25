from __future__ import annotations

import json

from scangrok.application import _run_shadow_evaluation


class FakeShadowEvaluator:
    def __init__(self, result):
        self.result = result
        self.calls = []

    def evaluate(self, candidate):
        self.calls.append(candidate)
        return self.result


def setup_item(*, quant_complete=True, policy_status="APPROVED_DIRECTIONAL"):
    return {
        "id": "AAPL_SHORT_TERM_BULLISH",
        "eligibility": "REJECTED_BY_QUANT",
        "technical": {
            "ticker": "AAPL",
            "style": "SHORT_TERM",
            "timeframe": "5m",
            "direction": "BULLISH",
            "status": "QUALIFIED",
            "reason": "RSI and KDJ confirm direction.",
            "rsi": 35.0,
            "k": 20.0,
            "d": 18.0,
            "j": 24.0,
            "crossover_recent": True,
            "bars": 120,
        },
        "quantitative": {
            "complete": quant_complete,
            "score": 61.0,
            "classification": "REJECT",
            "factor_scores": {
                "relative_strength": 60.0,
                "setup_quality": 70.0,
                "trend_strength": 55.0,
                "relative_volume": 65.0,
                "liquidity": 80.0,
            },
        },
        "quant_diagnostics": {"reasons": ["Relative strength is weak."]},
        "strategy_policy": {
            "status": policy_status,
            "spy_regime": {"regime": "BULLISH"},
            "stock_regime": {"regime": "BULLISH"},
            "vix_regime": {"regime": "NORMAL"},
        },
    }


def test_shadow_integration_runs_after_deterministic_decision_and_writes_sidecar(tmp_path):
    evaluator = FakeShadowEvaluator(
        {
            "decision": "APPROVE",
            "confidence": 0.74,
            "reasons": ["Trend and regime context offset the weaker relative-strength factor."],
            "model": "offline-test-model",
        }
    )
    report = {"setups": [setup_item()]}
    settings = {"ai_shadow_evaluation": {"enabled": True}}
    sidecar = tmp_path / "shadow" / "evaluations.jsonl"
    warnings = []

    records = _run_shadow_evaluation(
        report,
        settings,
        evaluator=evaluator,
        output_path=sidecar,
        warnings=warnings,
    )

    assert len(records) == 1
    assert evaluator.calls
    assert records[0].decision == "APPROVE"
    assert records[0].rule_based_decision == "REJECTED_BY_QUANT"
    assert records[0].options_data_status == "NOT_INTEGRATED"
    assert records[0].affects_scanner_decision is False
    assert records[0].can_authorize_order is False
    assert report["ai_shadow_evaluation"]["summary"]["approve"] == 1
    assert report["ai_shadow_evaluation"]["affects_scanner_decision"] is False
    row = json.loads(sidecar.read_text(encoding="utf-8").splitlines()[0])
    assert row["candidate_id"] == "AAPL_SHORT_TERM_BULLISH"
    assert row["rule_based_decision"] == "REJECTED_BY_QUANT"
    assert warnings == []


def test_shadow_integration_blocks_model_when_quant_evidence_is_incomplete(tmp_path):
    evaluator = FakeShadowEvaluator(
        {"decision": "APPROVE", "confidence": 0.99, "reasons": ["test"]}
    )
    report = {"setups": [setup_item(quant_complete=False)]}
    settings = {"ai_shadow_evaluation": {"enabled": True}}
    warnings = []

    records = _run_shadow_evaluation(
        report,
        settings,
        evaluator=evaluator,
        output_path=tmp_path / "evaluations.jsonl",
        warnings=warnings,
    )

    assert len(records) == 1
    assert records[0].decision == "INSUFFICIENT_EVIDENCE"
    assert records[0].evidence_sufficient is False
    assert evaluator.calls == []


def test_shadow_integration_skips_nonqualified_technical_setups(tmp_path):
    evaluator = FakeShadowEvaluator(
        {"decision": "APPROVE", "confidence": 0.99, "reasons": ["test"]}
    )
    item = setup_item()
    item["technical"]["status"] = "WATCHLIST"
    report = {"setups": [item]}
    warnings = []

    records = _run_shadow_evaluation(
        report,
        {"ai_shadow_evaluation": {"enabled": True}},
        evaluator=evaluator,
        output_path=tmp_path / "evaluations.jsonl",
        warnings=warnings,
    )

    assert records == ()
    assert evaluator.calls == []
    assert report["ai_shadow_evaluation"]["summary"]["evaluated"] == 0
