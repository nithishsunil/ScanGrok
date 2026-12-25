# V16.21 — AI Shadow Integration

## Purpose

V16.21 connects the V16.20 shadow-evaluation contract to the normal scan
orchestration. It reviews technically qualified candidates after deterministic
technical and Quant enrichment has completed. It records an independent
AI opinion but does not feed that opinion back into scanner eligibility,
rankings, options selection, risk controls, or execution.

The allowed labels are `APPROVE`, `REJECT`, and `INSUFFICIENT_EVIDENCE`. APPROVE means only that the candidate merits continued human research; it is not trade approval or a probability of profit.

## Provider and activation

The adapter reuses the existing Gemini text-generation client and configured
fast model tier. It is constructed only when `ai_shadow_evaluation.enabled: true`.
The default remains false. No model call is made while disabled. Provider
construction or generation errors fail closed and are recorded as
`INSUFFICIENT_EVIDENCE`.

```yaml
ai_shadow_evaluation:
  enabled: false
```

Enabling this setting permits Gemini API calls for candidates that pass the
candidate evidence gate. The existing `ai` settings and `GEMINI_API_KEY`
must also be configured. The feature does not change existing market-analysis
behavior.

## Candidate selection and evidence gate

Only technically `QUALIFIED` setups enter the shadow review. The evaluator
receives the technical direction and indicators, Quant score/classification
and factor data, Quant diagnostics, and stock/SPY/VIX strategy-policy context.

A model call is allowed only when Quant inputs are complete and the strategy
policy has a non-empty status. Otherwise the record is
`INSUFFICIENT_EVIDENCE` and no evaluator call occurs. This is a candidate
data-completeness gate; it is not a claim that the historical V16.19 reserved
test established predictive edge.

Options are explicitly marked `NOT_INTEGRATED` in this increment. The
reviewer is instructed not to infer options liquidity, Greeks, spreads, fills,
or profitability from missing data.

## Output and safety

Each record preserves the deterministic eligibility result and includes
`shadow_only=true`, `affects_scanner_decision=false`, and
`can_authorize_order=false`. Results are included in the JSON report
under `ai_shadow_evaluation` and appended to
`output/ai-shadow/evaluations.jsonl` by default (the sidecar path is
derived from the report output directory).

The shadow sidecar is write-only with respect to the scanner. An AI APPROVE
cannot promote a rejected candidate; an AI REJECT cannot alter a candidate's
deterministic status. There is no broker integration, SIM order, or live order
path in this feature.

## Validation

```powershell
python -m pytest -q tests/test_shadow_evaluation.py tests/test_shadow_integration.py tests/test_application.py
python -m ruff check --isolated --select E4,E7,E9,F scangrok tests scripts
```

Tests use an offline fake evaluator. They do not call Gemini or establish
predictive edge, options P&L, or trading profitability.
