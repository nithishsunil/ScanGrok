# Evidence Lineage and Population Reconciliation (V16.19)

V16.19 is a research-only audit of the exact source reports used by V16.18.
It reconciles V16.14 observations, V16.16 selected sessions, V16.17 baseline
sample counts, and V16.18 source-mapping totals.

## Run

Regenerate the source reports in chronological order, then run:

```powershell
python scripts/validate_regime_history.py --tickers AAPL,MSFT,NVDA --period 10y
python scripts/analyze_non_overlapping_diagnostics.py
python scripts/analyze_signal_stability.py
python scripts/analyze_evidence_depth.py
python scripts/reconcile_evidence_lineage.py
```

Output: `output/regime-validation/evidence-lineage-reconciliation.json`.

## Checks

- SHA-256 fingerprints of all four exact input JSON payloads.
- Version links declared by V16.18.
- Baseline and every seed-run selected-session count versus its declared sample count.
- Session uniqueness, source mapping, chronological order, and minimum horizon spacing.
- Full-period and reserved-test membership against V16.16's chronological 80/20 split.
- V16.17 baseline sample counts versus V16.16 source sample counts.
- V16.18 matched-session counts and match percentages versus independently recomputed mappings.

A mismatch is reported as `RECONCILIATION_REQUIRED`; the CLI exits with status 2.
A PASS proves lineage/population consistency only. It does not prove upstream data
quality, predictive edge, or options profitability.

## Boundaries

No model or thresholds are fitted. No scanner or signal rules change. AI is not
used as a final filter. No options P&L is calculated and no SIM or live orders
are placed. Reserved-test data is audited for leakage but never used to tune
parameters. Seed runs overlap and are sensitivity diagnostics, not independent
replications.
