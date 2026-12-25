"""V16.20 AI shadow evaluation; never changes scanner or execution decisions."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from math import isfinite
from pathlib import Path
from typing import Any, Literal, Protocol

ShadowDecision = Literal["APPROVE", "REJECT", "INSUFFICIENT_EVIDENCE"]
_ALLOWED_DECISIONS = {"APPROVE", "REJECT", "INSUFFICIENT_EVIDENCE"}


class ShadowEvaluator(Protocol):
    """Injected evaluator contract. This module provides no network client."""

    def evaluate(self, candidate: Mapping[str, Any]) -> Mapping[str, Any]:
        """Return decision, confidence (0..1), reasons, and optional model."""


@dataclass(frozen=True)
class ShadowEvaluationConfig:
    """Independent opt-in flag; disabled by default."""

    enabled: bool = False

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any] | None) -> ShadowEvaluationConfig:
        if values is None:
            return cls()
        if not isinstance(values, Mapping):
            raise TypeError("ai_shadow_evaluation settings must be a mapping.")
        enabled = values.get("enabled", False)
        if not isinstance(enabled, bool):
            raise ValueError("ai_shadow_evaluation.enabled must be a boolean.")
        return cls(enabled=enabled)


@dataclass(frozen=True)
class ShadowEvaluation:
    """Auditable sidecar result. It is never an eligibility or order instruction."""

    candidate_id: str
    rule_based_decision: str
    decision: ShadowDecision
    confidence: float
    reasons: tuple[str, ...]
    model: str | None
    evaluated_at: str
    evidence_sufficient: bool
    options_data_status: str
    shadow_only: bool = True
    affects_scanner_decision: bool = False
    can_authorize_order: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "rule_based_decision": self.rule_based_decision,
            "decision": self.decision,
            "confidence": self.confidence,
            "reasons": list(self.reasons),
            "model": self.model,
            "evaluated_at": self.evaluated_at,
            "evidence_sufficient": self.evidence_sufficient,
            "options_data_status": self.options_data_status,
            "shadow_only": self.shadow_only,
            "affects_scanner_decision": self.affects_scanner_decision,
            "can_authorize_order": self.can_authorize_order,
        }


def _validate_candidate(candidate: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(candidate, Mapping):
        raise TypeError("candidate must be a mapping.")
    try:
        encoded = json.dumps(dict(candidate), sort_keys=True, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError("candidate must contain JSON-safe values.") from exc
    return json.loads(encoded)


def _result(
    *,
    candidate_id: str,
    rule_based_decision: str,
    decision: ShadowDecision,
    confidence: float,
    reasons: tuple[str, ...],
    model: str | None,
    evidence_sufficient: bool,
    options_data_status: str,
) -> ShadowEvaluation:
    return ShadowEvaluation(
        candidate_id=candidate_id,
        rule_based_decision=rule_based_decision,
        decision=decision,
        confidence=confidence,
        reasons=reasons,
        model=model,
        evaluated_at=datetime.now(UTC).isoformat(),
        evidence_sufficient=evidence_sufficient,
        options_data_status=options_data_status,
    )


class ShadowEvaluationService:
    """Run an injected evaluator only when explicitly enabled and evidence exists.

    The return value is a separate record. No scanner, options, risk, or
    brokerage object is accepted or mutated by this service.
    """

    def __init__(
        self,
        config: ShadowEvaluationConfig | Mapping[str, Any] | None = None,
        evaluator: ShadowEvaluator | None = None,
    ) -> None:
        self.config = (
            config
            if isinstance(config, ShadowEvaluationConfig)
            else ShadowEvaluationConfig.from_mapping(config)
        )
        self.evaluator = evaluator

    def evaluate(
        self,
        *,
        candidate_id: str,
        rule_based_decision: str,
        candidate: Mapping[str, Any],
        evidence_sufficient: bool,
    ) -> ShadowEvaluation | None:
        if not self.config.enabled:
            return None
        if not isinstance(candidate_id, str) or not candidate_id.strip():
            raise ValueError("candidate_id must be a non-empty string.")
        if not isinstance(rule_based_decision, str) or not rule_based_decision.strip():
            raise ValueError("rule_based_decision must be a non-empty string.")
        if not isinstance(evidence_sufficient, bool):
            raise TypeError("evidence_sufficient must be a boolean.")

        facts = _validate_candidate(candidate)
        options_status = facts.get("options_data_status", "NOT_PROVIDED")
        if not isinstance(options_status, str) or not options_status.strip():
            options_status = "NOT_PROVIDED"

        if not evidence_sufficient:
            return _result(
                candidate_id=candidate_id,
                rule_based_decision=rule_based_decision,
                decision="INSUFFICIENT_EVIDENCE",
                confidence=0.0,
                reasons=("Research evidence gate not satisfied; evaluator was not called.",),
                model=None,
                evidence_sufficient=False,
                options_data_status=options_status,
            )

        if self.evaluator is None:
            return _result(
                candidate_id=candidate_id,
                rule_based_decision=rule_based_decision,
                decision="INSUFFICIENT_EVIDENCE",
                confidence=0.0,
                reasons=("No AI evaluator is configured; no provider call was made.",),
                model=None,
                evidence_sufficient=True,
                options_data_status=options_status,
            )

        try:
            raw = self.evaluator.evaluate(facts)
            if not isinstance(raw, Mapping):
                raise ValueError("evaluator result must be a mapping.")
            decision = raw.get("decision")
            confidence = raw.get("confidence")
            reasons = raw.get("reasons")
            model = raw.get("model")
            if decision not in _ALLOWED_DECISIONS:
                raise ValueError("decision must be APPROVE, REJECT or INSUFFICIENT_EVIDENCE.")
            if (
                isinstance(confidence, bool)
                or not isinstance(confidence, (int, float))
                or not isfinite(confidence)
                or not 0.0 <= confidence <= 1.0
            ):
                raise ValueError("confidence must be a finite number from 0 to 1.")
            if (
                not isinstance(reasons, list)
                or not reasons
                or any(not isinstance(item, str) or not item.strip() for item in reasons)
            ):
                raise ValueError("reasons must be a non-empty list of non-empty strings.")
            if model is not None and (
                not isinstance(model, str) or not model.strip()
            ):
                raise ValueError("model must be a non-empty string or null.")
            return _result(
                candidate_id=candidate_id,
                rule_based_decision=rule_based_decision,
                decision=decision,
                confidence=float(confidence),
                reasons=tuple(item.strip() for item in reasons),
                model=model.strip() if isinstance(model, str) else None,
                evidence_sufficient=True,
                options_data_status=options_status,
            )
        except Exception as exc:  # noqa: BLE001 - shadow failure must fail closed
            return _result(
                candidate_id=candidate_id,
                rule_based_decision=rule_based_decision,
                decision="INSUFFICIENT_EVIDENCE",
                confidence=0.0,
                reasons=(f"Shadow evaluator failed validation or execution: {type(exc).__name__}.",),
                model=None,
                evidence_sufficient=True,
                options_data_status=options_status,
            )


def append_shadow_evaluation(
    path: str | Path,
    evaluation: ShadowEvaluation,
) -> Path:
    """Append one JSONL sidecar record; never feeds it back into scan decisions."""
    if not isinstance(evaluation, ShadowEvaluation):
        raise TypeError("evaluation must be a ShadowEvaluation.")
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(evaluation.to_dict(), sort_keys=True, allow_nan=False))
        stream.write("\n")
    return destination
