# V16.20 — AI Final-Filter Shadow Evaluation

## Purpose

V16.20 introduces an isolated, opt-in evaluation contract for a future AI review
of candidates already evaluated by deterministic ScanGrok rules. The result is
a sidecar record only; it is not an eligibility decision, a trade instruction,
or an order authorization.

The allowed AI labels are:

- `APPROVE`
- `REJECT`
- `INSUFFICIENT_EVIDENCE`

Each record preserves the deterministic `rule_based_decision`, confidence
(0.0–1.0), structured reasons, model identifier when supplied, evidence status,
and options-data availability status. Every record explicitly states
`shadow_only=true`, `affects_scanner_decision=false`, and
`can_authorize_order=false`.

## Safety and evidence gates

- `ai_shadow_evaluation.enabled` defaults to `false`.
- Disabled mode returns no record and does not call an evaluator.
- The service has no built-in network or model-provider client. An evaluator
  must be explicitly injected; no provider is selected or called by default.
- If research evidence is insufficient, the service records
  `INSUFFICIENT_EVIDENCE` and does not call the evaluator. AI cannot promote a
  candidate past this gate.
- Missing/invalid evaluator output or an evaluator exception fails closed to
  `INSUFFICIENT_EVIDENCE`.
- Options data is recorded as supplied. Missing data is labeled
  `NOT_PROVIDED`; this layer does not infer liquidity, Greeks, spreads, IV, or
  options profitability.
- The module accepts no scanner, risk, or brokerage object and cannot mutate
  eligibility, options selection, risk limits, or order routing.
- JSONL output is a separate append-only sidecar and is not read by the scanner.

## Configuration

The independent setting is deliberately off:

```yaml
ai_shadow_evaluation:
  enabled: false
```

This is separate from the existing `ai` market-analysis configuration. It
does not turn existing AI analysis on or off.

## Integration contract

An explicitly selected provider adapter may later implement
`ShadowEvaluator.evaluate(candidate)`. Provider integration, credentials,
network calls, and scheduled execution are not part of this increment. Until
that is separately reviewed and enabled, the only test evaluator is an offline
fake.

Example:

```python
service = ShadowEvaluationService(
    config={"enabled": True},
    evaluator=offline_or_explicitly_configured_adapter,
)
record = service.evaluate(
    candidate_id="AAPL_SHORT_TERM_BULLISH",
    rule_based_decision="REJECTED_BY_QUANT",
    candidate={
        "ticker": "AAPL",
        "options_data_status": "UNAVAILABLE",
    },
    evidence_sufficient=True,
)
if record is not None:
    append_shadow_evaluation(
        "output/ai-shadow/evaluations.jsonl",
        record,
    )
```

The example does not connect this service to the scan or order pipeline. Any
future orchestration must keep the sidecar write-only with respect to scanner
decisions.

## Validation

Run:

```powershell
python -m pytest -q tests/test_shadow_evaluation.py tests/test_intelligence.py
python -m ruff check --isolated --select E4,E7,E9,F scangrok tests scripts
```

Tests cover disabled-by-default behavior, evidence gating, evaluator isolation,
strict output validation, fail-closed errors, preservation of the deterministic
decision, and sidecar serialization.

## Explicitly out of scope

- No AI provider/API calls or provider selection.
- No changes to scanner rules, Quant thresholds, candidate eligibility, or
  options selection.
- No use of AI output as the final production filter.
- No options P&L, Greeks, IV history, liquidity, spread, fill, or slippage
  conclusions beyond explicitly supplied fields.
- No broker interaction, SIM orders, or live orders.
- No change to TradeStation SIM-only/manual-approval/execution-disabled
  controls or existing risk limits.

This milestone creates a testable shadow boundary, not evidence of predictive
edge or options profitability.
