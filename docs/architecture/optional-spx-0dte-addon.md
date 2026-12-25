# Optional SPX 0DTE Add-on — Architecture and Quant Research Specification

**Status:** Design baseline; research and SIM validation only  
**Parent baseline:** `feature/v16-10-tradestation-sim`  
**Product boundary:** ScanGrok remains a general-purpose market scanner. SPX/SPXW 0DTE is an optional, independently enabled add-on.

## 1. Non-negotiable product boundary

ScanGrok's primary product remains its configurable equity-universe scanner and decision-support pipeline:

- Configurable universes and universe providers.
- Public.com primary / Yahoo Finance fallback for equity quote and liquidity data.
- Yahoo Finance OHLC history for the existing short-term and swing scan.
- Existing deterministic tradeability, RSI/KDJ setup classification, options qualification, quantitative/AI enrichments, and JSON/CSV/HTML reporting.
- Existing default CLI and scheduled scan behavior.

The 0DTE add-on MUST NOT:

1. Replace or redefine the equity scanner's purpose, default universe, setup rules, score, reports, or schedule.
2. Change `scangrok/scanner/dual_style_engine.py`, `rsi_engine.py`, or `kdj_engine.py` to make SPX 0DTE work.
3. Add SPX-only assumptions to shared equity models or provider defaults.
4. Become a required dependency for a normal ScanGrok installation or scan.
5. Change the default output of `python -m scangrok`.
6. Automatically submit any order, enable automation, or fall back to a live broker endpoint.

The default installation and default scan must behave exactly as they do when the add-on is absent or disabled.

## 2. Proposed isolation boundary

Place all SPX 0DTE-specific logic under a dedicated package:

```text
scangrok/
  addons/
    zero_dte/
      __init__.py
      config.py
      models.py
      signal_ingestion/
        tradingview.py
        schemas.py
      intelligence/
        quant_score.py
        regime.py
        strategy_router.py
      risk/
        risk_engine.py
        daily_guard.py
        exposure.py
      lifecycle/
        state_machine.py
        journal.py
      integrations/
        option_alpha.py
        tradestation_sim.py
      reporting/
        report_builder.py
```

This is a target boundary, not a direction to duplicate existing modules. Before implementation, reuse existing provider-neutral option-chain, contract, quote, risk, and reporting contracts where their semantics fit. Extend shared contracts only when the extension is backward-compatible and useful to the core scanner.

The add-on should have its own explicit entry point, for example:

```powershell
python -m scangrok.addons.zero_dte
```

Do not add an implicit 0DTE stage to the normal scan command. If a later CLI subcommand is desired, it must be explicitly opt-in and must not change existing CLI defaults.

## 3. Configuration and default behavior

Use a dedicated configuration section (or dedicated add-on YAML file) with a hard disabled default:

```yaml
addons:
  zero_dte:
    enabled: false
    instrument:
      underlying: SPX
      option_root: SPXW
      expiration_policy: SAME_DAY
      timezone: America/New_York
    execution:
      mode: SIM
      enabled: false
      live_trading_enabled: false
      automation_enabled: false
      broker: TRADESTATION
    risk:
      capital_budget: 5000
      max_daily_loss: 2000
      max_trade_loss: null # required explicit configuration before any order workflow
      reserve_defined_risk: true
      include_fees: true
      replenish_budget_from_wins: false
    signals:
      require_fresh_signal: true
      reject_duplicate_signals: true
      require_completed_bar: true
```

The $5,000 capital budget and $2,000 daily loss ceiling are the current project parameters for this add-on. A $2,000 daily loss is 40% of the stated capital budget; it is a hard ceiling, not a target or a suggested daily risk allowance. Keep the add-on blocked by default. Do not silently copy the existing V16.10 $500 per-trade setting into this add-on as an approved limit: `max_trade_loss` remains unset until explicitly approved. An unset/invalid per-trade cap must fail closed.

Do not change the existing general brokerage risk configuration as part of this add-on design. Any future change to shared brokerage limits requires its own explicit review and tests.

## 4. Data and integration responsibilities

### Core ScanGrok

The core scanner continues to scan its configured equity universe and produce its existing outputs. The add-on may consume stable shared contracts, but must not make the core scan depend on SPX data, TradingView, Option Alpha, or TradeStation.

### TradingView

TradingView may send a completed-bar SPX market signal to the add-on webhook. A signal is market context, not an option order. The gateway must validate authentication, schema version, timestamp, symbol/root, session, freshness, duplicate ID, and completed-bar status. Reject stale, malformed, duplicate, out-of-session, or unsupported signals with an auditable reason.

### Python intelligence

Python validates the signal, calculates the 0DTE-specific score and market regime, routes a candidate strategy, applies risk gates, and records the decision. This layer is deterministic and is the authority for whether a signal is eligible for further processing.

### Option Alpha

Treat Option Alpha as a candidate strategy/automation integration only after its current documented webhook, strategy, contract-selection, and broker-routing capabilities are verified. Do not assume an inbound webhook can pass arbitrary dynamic strikes, Greeks, or multi-leg contract instructions. Do not assume its TradeStation connection targets a TradeStation SIM account. Until verified, use a paper/sandbox test and do not route orders.

### TradeStation

The existing V16.10 integration is SIM-only and has execution disabled by default. Preserve the fixed SIM host and no-live-fallback behavior. Use broker-sourced account, order, fill, position, and P&L reconciliation before any order workflow is enabled. Current V16.10 documentation says daily realized P&L and open-position risk are operator-attested workflow inputs; this is a release blocker for automated risk approval, not a reason to bypass the guard.

There must be exactly one order-submission path in any test. Do not allow Option Alpha and Python to submit the same trade independently. No live order route is in scope.

## 5. 0DTE quantitative scoring — research baseline

This is a separate 0DTE score. It does not replace ScanGrok's existing equity setup classification or quantitative score.

| Component | Initial weight | Features to evaluate |
|---|---:|---|
| Trend | 25 | Multi-timeframe direction, EMA slope/alignment, higher-high/lower-low structure |
| Momentum | 20 | RSI behavior, rate of change, MACD/histogram or equivalent momentum confirmation |
| VWAP | 15 | Price versus session VWAP, VWAP slope, distance normalized by ATR |
| Market structure | 15 | Opening range, prior high/low, support/resistance breaks and retests |
| Volume | 10 | Relative volume, impulse participation, volume confirmation |
| Volatility suitability | 10 | Realized/intraday volatility, range expansion, event/volatility dislocation |
| Time of day | 5 | Session phase and empirically validated time-of-day behavior |
| **Total** | **100** | |

### Scoring rules

- Every feature must be computed using information available at the decision timestamp. No future bars, eventual session high/low, or post-entry data may enter the entry score.
- Use completed bars for the initial implementation. Intrabar signals require a separately specified and tested policy.
- Normalize features to bounded, documented sub-scores. Missing or stale required inputs reduce eligibility or reject the signal; they must not be silently imputed as favorable values.
- Correlated indicators must not be counted as independent confirmations without measuring their redundancy.
- Store component scores, raw feature values, data timestamps, source provenance, and reason codes with every decision.
- Keep the score separate from AI assessments. AI is advisory and must never override deterministic risk or eligibility gates.
- Initial score bands (for research only): 80–100 strong, 70–79 qualified, 60–69 watch, below 60 no trade. These are hypotheses, not validated thresholds. No order eligibility threshold is finalized until out-of-sample testing.
- A high score is not a probability of profit and must not be labeled as one.

### Market regime

Classify the session into at least:

- Directional bullish trend.
- Directional bearish trend.
- Range / mean-reverting.
- High-volatility / unstable.
- Insufficient or conflicting data (no trade).

Regime classification must be deterministic, timestamped, explainable, and tested independently from the score. High-volatility or conflicting conditions may produce a no-trade decision even when a directional score is high.

### Strategy routing

The router emits a candidate, not an order:

- Strong bullish: long call or bull call debit spread.
- Strong bearish: long put or bear put debit spread.
- Moderately bullish with suitable volatility and defined risk: bull put credit spread.
- Moderately bearish with suitable volatility and defined risk: bear call credit spread.
- Range, unstable, or unclear: no trade unless a separately validated range strategy is introduced.

All short-premium strategies must remain defined-risk verticals. Naked options are prohibited. Contract selection must independently verify same-day expiration, liquidity, bid/ask quality, spread width, available Greeks, and max loss. If required option-chain fields are unavailable from the chosen provider, reject the candidate rather than fabricate values.

## 6. Trade-log research protocol

The supplied 89-row SPX ledger is a research sample, not a training-ready feature dataset and not evidence of a production edge.

Before fitting thresholds or changing rules:

1. Validate schema, row uniqueness, timestamps, entry/exit chronology, option type, strategy legs, quantity, multiplier, fees, and P&L sign conventions.
2. Reconcile the ledger's `pnl`, `risk`, `premium`, `ror`, `returnPct`, and close-price semantics. Do not recompute P&L from entry/close prices until the sign and spread conventions are confirmed.
3. Distinguish trades closed before expiration from positions that expired. Preserve the original status and exit reason.
4. Group trades by trading session and identify overlapping positions. Multiple positions opened from the same underlying signal are correlated exposures, not independent samples.
5. Treat `highReturnPct` and `lowReturnPct` as post-entry path information for exit research only. They are forbidden as entry-time score features.
6. Join each trade to timestamped underlying bars and, where available, option quote/Greeks snapshots as-of entry and throughout the holding period.
7. Record missing data explicitly. Do not infer VWAP, trend, volatility, volume, Greeks, or signal conditions from the final daily underlying close.
8. Use chronological train/validation/test splits and walk-forward evaluation. Keep all trades from a given session in the same split to reduce leakage.
9. Report expectancy per trade, profit factor, average win/loss, maximum drawdown, daily loss distribution, exposure, time in trade, giveback from maximum favorable excursion, and results by strategy, regime, time-of-day, and exit policy.
10. Compare against simple baselines and include fees, realistic bid/ask execution, slippage, rejected/partial fills, and no-trade days.

The current sample spans only 19 distinct trading dates. It is too small and too concentrated to support a reliable machine-learned model or claims of durable profitability. Use it to generate hypotheses and tests, not to overfit weights.

## 7. Exit and position-management research

The ledger suggests that positions marked expired deserve focused review, but status alone does not prove that holding to expiration caused every loss. Reconstruct each trade's path before changing exits.

Evaluate exit policies independently by strategy and regime:

- Profit-taking at multiple candidate percentages of initial risk/credit/debit.
- Defined stop-loss and thesis-invalidation exits.
- Time-based exits and end-of-session liquidation rules.
- Trailing protection after a favorable move.
- Maximum holding time and no-new-entry cutoff.
- Spread-specific exits based on conservative executable bid/ask marks.

Do not ship a single universal stop or profit target based solely on the 89-row aggregate. Select policies using walk-forward tests and include realistic spread pricing and slippage. No position should be allowed to expire merely because the automation lacks a close path; if a safe exit cannot be verified, block entry.

## 8. Risk model and fail-closed controls

The add-on's risk service is separate from the existing general scanner and must enforce:

- Capital budget: $5,000.
- Daily loss ceiling: $2,000.
- Explicit approved per-trade maximum; unset means reject.
- Defined-risk positions only; no naked options.
- Aggregate open-risk and buying-power checks.
- Duplicate signal/order prevention and one active submission path.
- Fresh quotes and valid same-day contract identity.
- SIM account identity and fixed SIM endpoint.
- Execution disabled by default, automation disabled by default, live trading disabled unconditionally.

For the first safe implementation, reserve the full maximum remaining loss for each open position and add realized daily losses; do not replenish the budget from wins. Track unrealized P&L separately for monitoring and exit triggers. Avoid double-counting the same open-position loss as both full reserved max loss and a second unrealized-loss debit. The risk ledger must reconcile broker positions, working orders, fills, fees, and realized P&L; stale or missing broker state means no new entries.

Proposed warning stages for research/configuration review: 50% of daily loss limit ($1,000) warning; 75% ($1,500) block risk-increasing entries unless a separately approved policy allows them; 100% ($2,000) hard entry lockout. These stages are proposed guardrails, not a claim that a loss cap can be guaranteed. Gaps, slippage, rejected exits, and execution outages can exceed a configured limit.

Maximum loss calculations:
- Long option: premium paid × 100 × contracts.
- Debit vertical: net debit × 100 × spreads.
- Credit vertical: (spread width − net credit) × 100 × spreads.

Use Decimal arithmetic and conservative executable prices. The $2,000 daily ceiling is 40% of the stated $5,000 capital budget and should be treated as an outer stop, never a target.

## 9. Lifecycle and audit trail

Use an explicit state machine:

`RECEIVED → VALIDATED → SCORED → REGIME_CLASSIFIED → STRATEGY_SELECTED → RISK_CHECKED → APPROVED → ROUTED → ORDER_PENDING → OPEN → EXIT_PENDING → CLOSED → RECONCILED`

Any failed validation, unavailable dependency, stale market data, risk breach, or uncertain order state must transition to a rejected/blocked/manual-review state. Persist signal ID, idempotency key, source timestamps, feature snapshot, score breakdown, regime, candidate strategy, contract details, risk calculation, approval status, rejection reason, integration reference, broker order/fill IDs, and final reconciled P&L.

## 10. Delivery sequence and acceptance criteria

### Phase 0 — Compatibility and feasibility (no orders)

- Confirm the V16.10 branch and existing contracts are the integration baseline.
- Verify Option Alpha's documented webhook and TradeStation SIM routing capabilities.
- Verify the chosen options provider's documented SPX/SPXW same-day chain, quote, liquidity, and Greeks coverage.
- Define the authoritative SIM account/position/P&L reconciliation source.
- Keep all execution disabled.

### Phase 1 — Research data and replay

- Build a strict importer/validator for the trade ledger.
- Add data-quality and session-level exposure reports.
- Build an as-of market-data join/replay interface.
- Establish baseline metrics and chronological holdout splits.

### Phase 2 — Isolated signal and intelligence package

- Add the disabled-by-default add-on configuration and TradingView signal schema.
- Implement deterministic feature extraction, scoring, regime classification, and candidate routing.
- Add unit tests for missing/stale data, time zones, duplicate signals, completed-bar rules, and no-trade regimes.
- Confirm the normal ScanGrok CLI/report outputs are byte-for-byte or behaviorally unchanged.

### Phase 3 — Risk and paper/SIM reconciliation

- Implement add-on-specific Decimal risk gates and a broker-sourced daily risk ledger.
- Test open-risk reservation, realized loss accounting, fees, partial fills, cancellations, rejected orders, duplicate events, stale account state, and daily lockout.
- Keep execution disabled until the reconciliation and SIM endpoint checks pass.

### Phase 4 — Optional integration and end-to-end SIM

- Integrate only one verified order route.
- Test the complete lifecycle in SIM with manual approval and no live fallback.
- Keep automation disabled by default.
- Require full test suite, Ruff, CI, and explicit human review before changing any execution gate.

### Definition of done

- A normal ScanGrok run works with the add-on absent or disabled.
- Existing equity scanner setup rules, scores, providers, CLI, schedule, and report schemas are unchanged.
- 0DTE has its own configuration, entry point, models, tests, risk ledger, and reports.
- No live endpoint or live account fallback exists.
- No automated order submission is enabled by default.
- All risk decisions are deterministic, explainable, Decimal-based, and fail closed.
- Research claims are supported by out-of-sample results, not by in-sample win rate alone.

---

**Implementation instruction:** Treat this document as the scope contract for the add-on. Do not refactor the core scanner to accommodate 0DTE. Reuse shared capabilities through narrow interfaces and keep the default ScanGrok product unchanged.
