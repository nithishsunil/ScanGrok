"""Tests for the isolated V16.20 AI shadow evaluator."""

import json

from scangrok.intelligence.shadow_evaluation import (
    ShadowEvaluationConfig,
    ShadowEvaluationService,
    append_shadow_evaluation,
)


class FakeEvaluator:
    def __init__(self, result):
        self.result = result
        self.calls = []

    def evaluate(self, candidate):
        self.calls.append(candidate)
        return self.result


def test_shadow_feature_is_disabled_by_default_and_does_not_call_evaluator():
    evaluator = FakeEvaluator(
        {"decision": "APPROVE", "confidence": 0.9, "reasons": ["Looks strong."]}
    )
    service = ShadowEvaluationService(evaluator=evaluator)

    result = service.evaluate(
        candidate_id="AAPL_SHORT_TERM_BULLISH",
        rule_based_decision="REJECTED_BY_QUANT",
        candidate={"ticker": "AAPL"},
        evidence_sufficient=True,
    )

    assert result is None
    assert evaluator.calls == []


def test_insufficient_research_evidence_blocks_evaluator_call():
    evaluator = FakeEvaluator(
        {"decision": "APPROVE", "confidence": 0.99, "reasons": ["Looks strong."]}
    )
    service = ShadowEvaluationService({"enabled": True}, evaluator)

    result = service.evaluate(
        candidate_id="NVDA_SWING_BULLISH",
        rule_based_decision="WATCHLIST",
        candidate={"ticker": "NVDA"},
        evidence_sufficient=False,
    )

    assert result.decision == "INSUFFICIENT_EVIDENCE"
    assert result.confidence == 0.0
    assert evaluator.calls == []
    assert result.rule_based_decision == "WATCHLIST"


def test_shadow_approval_never_changes_rule_decision_or_authorizes_order():
    evaluator = FakeEvaluator(
        {
            "decision": "APPROVE",
            "confidence": 0.82,
            "reasons": ["Directional evidence is internally consistent."],
            "model": "test-model",
        }
    )
    service = ShadowEvaluationService(ShadowEvaluationConfig(enabled=True), evaluator)

    result = service.evaluate(
        candidate_id="AAPL_SHORT_TERM_BULLISH",
        rule_based_decision="REJECTED_BY_QUANT",
        candidate={"ticker": "AAPL", "options_data_status": "UNAVAILABLE"},
        evidence_sufficient=True,
    )

    assert result.decision == "APPROVE"
    assert result.rule_based_decision == "REJECTED_BY_QUANT"
    assert result.affects_scanner_decision is False
    assert result.can_authorize_order is False
    assert result.shadow_only is True
    assert result.options_data_status == "UNAVAILABLE"
    assert evaluator.calls == [{"options_data_status": "UNAVAILABLE", "ticker": "AAPL"}]


def test_missing_evaluator_fails_closed_without_provider_call():
    service = ShadowEvaluationService({"enabled": True})

    result = service.evaluate(
        candidate_id="MSFT_SWING_BEARISH",
        rule_based_decision="QUALIFIED",
        candidate={"ticker": "MSFT"},
        evidence_sufficient=True,
    )

    assert result.decision == "INSUFFICIENT_EVIDENCE"
    assert "No AI evaluator" in result.reasons[0]


def test_invalid_evaluator_output_fails_closed():
    evaluator = FakeEvaluator(
        {"decision": "PROMOTE", "confidence": 2, "reasons": []}
    )
    service = ShadowEvaluationService({"enabled": True}, evaluator)

    result = service.evaluate(
        candidate_id="AAPL",
        rule_based_decision="QUALIFIED",
        candidate={"ticker": "AAPL"},
        evidence_sufficient=True,
    )

    assert result.decision == "INSUFFICIENT_EVIDENCE"
    assert result.confidence == 0.0
    assert result.affects_scanner_decision is False


def test_evaluator_exception_isolated_as_insufficient_evidence():
    class BrokenEvaluator:
        def evaluate(self, candidate):
            raise TimeoutError("provider unavailable")

    service = ShadowEvaluationService({"enabled": True}, BrokenEvaluator())
    result = service.evaluate(
        candidate_id="AAPL",
        rule_based_decision="QUALIFIED",
        candidate={"ticker": "AAPL"},
        evidence_sufficient=True,
    )

    assert result.decision == "INSUFFICIENT_EVIDENCE"
    assert "TimeoutError" in result.reasons[0]


def test_candidate_must_be_json_safe_before_evaluator_call():
    evaluator = FakeEvaluator({})
    service = ShadowEvaluationService({"enabled": True}, evaluator)

    try:
        service.evaluate(
            candidate_id="AAPL",
            rule_based_decision="QUALIFIED",
            candidate={"bad": object()},
            evidence_sufficient=True,
        )
    except ValueError as exc:
        assert "JSON-safe" in str(exc)
    else:
        raise AssertionError("Expected JSON-safe candidate validation.")

    assert evaluator.calls == []


def test_sidecar_writer_appends_jsonl_without_changing_decision(tmp_path):
    evaluator = FakeEvaluator(
        {
            "decision": "REJECT",
            "confidence": 0.75,
            "reasons": ["Signal evidence is selection-sensitive."],
        }
    )
    service = ShadowEvaluationService({"enabled": True}, evaluator)
    result = service.evaluate(
        candidate_id="NVDA_SWING_BULLISH",
        rule_based_decision="QUALIFIED",
        candidate={"ticker": "NVDA", "options_data_status": "NOT_PROVIDED"},
        evidence_sufficient=True,
    )
    output = append_shadow_evaluation(
        tmp_path / "shadow" / "evaluations.jsonl", result
    )

    row = json.loads(output.read_text(encoding="utf-8").splitlines()[0])
    assert row["decision"] == "REJECT"
    assert row["rule_based_decision"] == "QUALIFIED"
    assert row["shadow_only"] is True
    assert row["affects_scanner_decision"] is False
    assert row["can_authorize_order"] is False
    assert row["options_data_status"] == "NOT_PROVIDED"
