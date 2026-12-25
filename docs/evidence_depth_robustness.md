# Evidence Depth and Robustness Expansion (V16.18)

V16.18 is a research-only diagnostic layer. It joins the V16.14
`regime-walk-forward.json` observation history to the exact selected sessions
in V16.16 non-overlapping seed runs and carries forward V16.17 evidence
qualification labels.

## Run

To expand historical depth beyond the current 5-year baseline, regenerate all three source reports in chronological order using the supported 10-year Yahoo history window (subject to provider coverage):

```powershell
python scripts/validate_regime_history.py --tickers AAPL,MSFT,NVDA --period 10y
python scripts/analyze_non_overlapping_diagnostics.py
python scripts/analyze_signal_stability.py
python scripts/analyze_evidence_depth.py
```

Output: `output/regime-validation/evidence-depth-robustness.json`

## Diagnostics

For each ticker, horizon, and separate full-period/reserved-test window:

- Reports decision-history coverage by stock trend regime, SPY regime, VIX
  regime, directional side, policy status, and signal/no-signal status.
- Maps V16.16 baseline and every seed-run selected session back to the
  V16.14 observation record.
- Summarizes directional hit rate, mean signed stock return, and
  SPY-relative signed excess within each regime.
- Reports seed-run distributions for regime-level sample counts and outcomes.
- Flags underpopulated regimes, regime-level sign instability, and unmatched
  selected sessions.
- Preserves V16.17 full-period and reserved-test qualification labels.

Default regime evidence floors are 10 full-period selected samples and 5
reserved-test selected samples. These are explicit diagnostic floors, not
fitted or optimized thresholds. Thin regimes remain underpowered; no pooling
or imputation is used to manufacture sample depth.

## Boundaries

- Full-period and reserved-test results are kept separate.
- Seed runs overlap and are not independent replications.
- A descriptive positive pattern is not a validated edge or a promotion
  decision. V16.18 never marks any signal or regime as trading eligible.
- No AI final filter, model fitting, threshold fitting, signal-rule changes,
  options P&L, broker access, or orders.
- Underlying-stock returns omit option Greeks, liquidity, bid/ask spreads,
  fills, slippage, fees, and portfolio risk.
