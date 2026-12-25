# Signal Stability and Evidence Qualification (V16.17)

V16.17 is a research-only qualification layer over the V16.16
selection-sensitivity report. It does not recalculate signals or outcomes.

## Run

Generate the V16.16 report first:

```powershell
python scripts/analyze_non_overlapping_diagnostics.py
python scripts/analyze_signal_stability.py
```

Input: `output/regime-validation/selection-sensitivity.json`  
Output: `output/regime-validation/signal-stability.json`

Optional evidence floors:

- `--minimum-full-period-samples` (default 20)
- `--minimum-reserved-test-samples` (default 10)

## What is reported

For every ticker, horizon, and evaluation window, V16.17 reports p10, p25,
median, p75, and p90 distributions across all V16.16 starting-signal runs for
sample count, hit rate, mean directional return, and mean SPY-relative excess.
The complete seed-run distribution is summarized; no best seed is selected.

The full period and reserved test period are qualified independently. A
window is marked `INSUFFICIENT_EVIDENCE` when either its baseline non-overlap
sample count or median seed-run sample count is below the applicable floor.
A window is marked `SELECTION_SENSITIVE` when a primary return/excess result
changes sign or its seed-run range crosses zero. Positive/negative
evidence classification requires sufficient samples, no sign instability,
and matching non-zero signs for baseline directional return and
benchmark-relative excess. If the baseline 95% bootstrap interval or at least
half of available seed-run intervals include zero, the result is marked
`WIDE_UNCERTAINTY`. Only `CONSISTENT_POSITIVE` is promotion-qualified;
`CONSISTENT_NEGATIVE` is qualified negative evidence, not a candidate for
promotion. Other combinations remain mixed or incomplete.

## Interpretation and boundaries

- The default floors (20 full-period, 10 reserved-test samples) are explicit
  evidence-screen settings, not statistically optimized cutoffs.
- Seed runs overlap in their underlying observations. Their percentiles are
  descriptive sensitivity summaries, not independent replications or
  confidence intervals.
- A qualified status is not proof of predictive edge, options profitability,
  or readiness for live trading.
- Reserved-test results remain separate and cannot be used to tune thresholds.
- This layer does not use AI as a final signal filter, fit a model, fit
  thresholds, change scanner rules, calculate options P&L, or place orders.
- Options liquidity, Greeks, bid/ask spreads, fills, slippage, commissions,
  and portfolio-level risk are not modeled.
