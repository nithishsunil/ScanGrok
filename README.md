# ScanGrok

ScanGrok is a Python-based market scanner with configurable equity universes,
market-data providers, deterministic tradeability filters, quantitative
scoring, and optional AI-assisted market analysis.

## Public.com read-only integration (V16.5)

Set these environment variables in your local `.env` file:

```dotenv
PUBLIC_ACCOUNT_NUMBER=your_public_account_id
PUBLIC_SECRET_KEY=your_public_secret_key
```

The Public.com adapter authenticates with the personal secret key, retrieves
the available accounts, reads portfolio balances and positions, and retrieves
equity quotes. If only one account is available, the account selector may be
omitted. If multiple accounts are available, configure
`PUBLIC_ACCOUNT_NUMBER` with the matching Public account ID/number.

The adapter is read-only. It does not expose order placement, replacement, or
cancellation methods. Never commit `.env` or paste brokerage secrets into chat.

The quote endpoint requires the `marketdata` scope on the Public API key.
See the [Public API quickstart](https://public.com/api/docs/quickstart),
[account portfolio guide](https://public.com/api/docs/templates/get-account-balance),
and [quote endpoint documentation](https://public.com/api/docs/resources/market-data/get-quotes).


## Unified market data and fallback (V16.6)

The configured market-data chain uses Public.com as the primary real-time
equity quote source and Yahoo Finance as the secondary source. Public quotes
provide the last trade and its timestamp; Yahoo supplies the 20-completed-
session average daily dollar volume used by ScanGrok's liquidity filter.

A fresh Public last trade is combined with Yahoo's liquidity metric. If the
Public quote is missing, invalid, or older than
`market_data.max_quote_age_seconds`, ScanGrok uses a complete fresh Yahoo
quote instead. Provider provenance is retained separately for price and
liquidity, and fallback decisions are included in the returned market-data
batch diagnostics.

The provider factory is available as
`scangrok.market.market_data_factory.build_market_data_provider(settings)`.
Pass the mapping returned by `load_settings()`; credentials are read from
`PUBLIC_SECRET_KEY` and the optional `PUBLIC_ACCOUNT_NUMBER` environment
variables. This integration remains read-only and never submits orders.


## Reporting engine (V16.8)

The reporting layer converts existing scan results and optional enrichments into
versioned JSON, CSV, and self-contained HTML reports. It does not change scanner
eligibility or scoring decisions.

Use `build_scan_report()` with a `ScanBatch`; optionally provide the
`QualifiedOptionsBatch`, quantitative scores, AI assessments, and provider
provenance. Enrichment mappings are keyed by
`setup_report_key(setup)`. Missing enrichments remain blank/null rather than
being inferred.

```python
from scangrok.reporting.report_builder import build_scan_report, write_scan_report

report = build_scan_report(scan_batch)
files = write_scan_report(report, "output/reports")
```

The default output includes JSON for complete structured data, CSV for
spreadsheet analysis, and HTML for a readable summary. AI scores are explicitly
advisory quality assessments, not probabilities of profit; deterministic
Python eligibility and risk rules remain authoritative. Reports contain no
brokerage credentials and do not place or manage orders.


## Scan orchestration and CLI (V16.9)

V16.9 adds an end-to-end technical scan command. Yahoo Finance is the OHLC
source for both configured scanner timeframes: five-minute candles for
short-term setups and daily candles for swing setups. Each ticker is isolated,
so missing or invalid Yahoo history is recorded as a per-symbol data error
instead of stopping the remaining scan.

Run the configured universe:

```powershell
python -m scangrok --output-dir output/reports --formats json,csv,html
```

Run a small explicit ticker set without refreshing the configured universe:

```powershell
python -m scangrok --tickers AAPL,MSFT,NVDA --output-dir output/reports
```

Useful arguments:

- `--settings`: YAML settings path (default `config/settings.yaml`)
- `--env`: environment file path (default `.env`)
- `--tickers`: optional comma-separated ticker override
- `--max-tickers`: cap the selected universe for a bounded run
- `--output-dir`: report destination (default `output/reports`)
- `--formats`: comma-separated subset of `json,csv,html`

The orchestration layer only supplies historical OHLC to the existing
`scan_watchlist()` engine. It does not change RSI/KDJ rules, eligibility,
quantitative scoring, AI assessments, or options selection. Report failures
are returned as warnings and do not discard completed scan results. This
milestone does not place orders or invoke brokerage trading actions.


## TradeStation SIM execution foundation (V16.10)

The TradeStation integration is SIM-only. Its API base URL is fixed to
`https://sim-api.tradestation.com/v3`; the LIVE host and live-account secret
are not read by this integration. Keep these existing GitHub repository
secrets populated: `TS_CLIENT_ID`, `TS_CLIENT_SECRET`, `TS_REFRESH_TOKEN`,
and `TS_SIM_ACCOUNT_ID`.

The scheduled scanner remains independent of brokerage execution. To verify
the SIM account, run **Actions → TradeStation SIM account verification**.
To request an option-spread preview, run
**Actions → TradeStation SIM order preview and approval** with mode
`preview`. The current order validator supports only two-leg, same-expiration
vertical call or put spreads using opening actions, a DAY limit order, and a
positive net debit/credit. It calculates worst-case max loss using the
100-share option multiplier and applies the configured $500 per-trade and
$1,250 daily risk limits.

The order workflow has two phases: a broker preview first, then a separate
submission job that consumes the exact preview artifact and is gated by the
`tradestation-sim-approval` GitHub Environment. Configure that Environment
with required reviewers in repository Settings → Environments. The workflow
also requires a typed approval phrase for submission. A broker preview is not
an order and does not reserve a fill.

**Submission remains disabled by default** while
`brokerage.execution_enabled: false`. Do not enable it until the preview
workflow, environment protection, account verification, and risk-state
reconciliation have been validated. The daily realized PnL and open-position
risk values are currently operator-attested workflow inputs, not broker-
reconciled values; therefore order submission must remain disabled until a
broker-sourced daily risk ledger is implemented. Never use this manual input
as a substitute for verifying actual SIM positions and PnL.

If a submission request times out, do not rerun it immediately. Check the
TradeStation SIM order list first; the client intentionally does not retry
order submissions because the broker may already have received the request.


Run the historical validation locally for a small ticker sample:

```powershell
python scripts/validate_regime_history.py --tickers AAPL,MSFT,NVDA --period 10y
```

The JSON output is written to `output/regime-validation/regime-walk-forward.json`.
Use the per-horizon sample counts before interpreting hit rates; low sample
counts are not meaningful. The command downloads public Yahoo daily history
and is research-only.



## Regime validation diagnostics (V16.12)

V16.12 extends the research-only chronological evaluator with a simple
20-session price-momentum baseline, bullish/bearish signal breakdowns, and
regime-frequency diagnostics. These comparisons help distinguish whether the
current policy adds information beyond a basic momentum rule and whether
results are concentrated in one signal direction.

The evaluator also passes the classified stock direction into the policy
evaluation so the allowed/blocked strategy diagnostics match bullish versus
bearish signals. It does not fit thresholds, optimize parameters, approve new
option structures, or place orders. A negative signed return or weak hit rate
is a diagnostic finding, not a trading recommendation.

Interpret the baseline and policy results using matching dates and sample
counts. Important: the matched 20-session momentum reference is directionally
coupled to the policy because bullish/bearish regime classification uses the
same 20-session return sign. Equal policy and matched-momentum metrics are
therefore expected on approved directional dates and are not evidence of an
aggregation defect or independent policy outperformance. Use the new matched
buy-and-hold metrics as an independent same-date directional reference, and
review the reported momentum-direction agreement percentage.

This remains an underlying-stock regime study, not an options P&L backtest; it
excludes option fills, bid/ask spreads, slippage, fees, and portfolio-level
risk.


## Directional signal quality research (V16.13)

V16.13 adds a separate research-only audit for the existing V16.12 observations. It reports bullish and bearish outcomes separately, breaks out VIX regimes, includes Wilson 95% confidence intervals for hit rates, and summarizes mean/median signed returns and dispersion. It does not fit a model, tune thresholds, change signal decisions, or place orders.

The audit divides the chronological decision-session sequence into 60% train, 20% validation, and 20% test partitions by default. It purges the maximum requested forward horizon of decision sessions before each boundary so a forward outcome window from one partition cannot cross into the next. These are descriptive partitions only; no parameters are learned from train or validation. The final test partition is reserved for final reporting. Confidence intervals do not account for dependence between overlapping market observations, and small samples are explicitly flagged.

Run after generating the V16.12 report:

```powershell
python scripts/analyze_directional_quality.py
```

Input: `output/regime-validation/regime-walk-forward.json`  
Output: `output/regime-validation/directional-quality.json`

Optional arguments: `--train-fraction`, `--validation-fraction`, and `--minimum-samples`. This remains an underlying-stock research diagnostic, not an options P&L backtest. It excludes option prices, bid/ask spreads, fills, slippage, fees, and portfolio-level risk. Execution remains disabled and this tool never submits orders.



## Benchmark-relative directional quality research (V16.14)

V16.14 extends the V16.13 descriptive audit to address a key limitation in
stock-direction results: a bullish call can appear successful during a broad
market or long-term stock uptrend without adding predictive value.

The walk-forward observations now include forward SPY returns on the exact
same decision dates, stock-minus-SPY excess returns, and a descriptive stock
trend label at the decision close. Trend labels are based only on information
available at that close: UPTREND requires price above its 50-session average
and positive 20-session momentum; DOWNTREND requires price below its 50-session
average and negative 20-session momentum; all other cases are MIXED.

The directional-quality report compares:
- Every eligible decision session (unconditional stock and SPY baselines).
- All eligible sessions within each UPTREND/DOWNTREND/MIXED stock-trend group.
- The exact directional-signal dates (matched stock and SPY returns).
- Matched results by BULLISH/BEARISH signal side and stock-trend group.
- Signal-side-signed arithmetic excess return versus SPY. Positive values mean
  the called direction outperformed SPY on the same dates. This is not
  beta-adjusted alpha, risk-adjusted performance, or options P&L.

Regenerate the source walk-forward report first, then run the analyzer:

```powershell
python scripts/validate_regime_history.py --tickers AAPL,MSFT,NVDA --period 10y
python scripts/analyze_directional_quality.py
```

The analyzer rejects an older V16.12/V16.13 source report that lacks the new
SPY-return and trend fields. This prevents silently reporting empty benchmark
comparisons. All outputs remain descriptive and research-only: no model or
threshold fitting, no signal changes, no options backtest, and no orders.


## Signal stability and evidence qualification (V16.17)

V16.17 summarizes the distribution of V16.16 non-overlapping results across
all chronological starting-signal seeds and applies explicit minimum-sample
evidence screens. It reports p10/p25/median/p75/p90 for sample count, hit rate,
directional return, and SPY-relative excess. Full-period and reserved-test
results are qualified separately. Small samples are marked
`INSUFFICIENT_EVIDENCE`; sign changes or ranges crossing zero are marked
`SELECTION_SENSITIVE`; zero-crossing bootstrap intervals are flagged as
`WIDE_UNCERTAINTY`. Only consistent positive evidence can pass the
promotion-qualified status; consistent negative evidence is not promoted.
No best-performing seed is selected.

Run after generating the V16.16 report:

```powershell
python scripts/analyze_signal_stability.py
```

Input: `output/regime-validation/selection-sensitivity.json`  
Output: `output/regime-validation/signal-stability.json`

Defaults are 20 samples for full-period evidence and 10 for the reserved test;
these are explicit evidence-screen settings, not fitted or statistically
optimized thresholds. Seed runs overlap and their percentiles are descriptive,
not independent replications. This remains research-only: no AI final filter,
model/threshold fitting, signal changes, options P&L, or orders.


## Evidence depth and robustness expansion (V16.18)

V16.18 joins V16.14 walk-forward observations to V16.16 non-overlapping
selected sessions and V16.17 evidence classifications. It reports signal
coverage by stock trend, SPY and VIX regimes; computes regime-level directional
returns and SPY-relative excess for baseline and seed-run selections; and flags
thin or selection-sensitive regimes. Full-period and reserved-test evidence
remain separate.

To increase the history window beyond the current 5-year baseline, regenerate source reports using the supported 10-year Yahoo history window (subject to provider coverage), then run:

```powershell
python scripts/validate_regime_history.py --tickers AAPL,MSFT,NVDA --period 10y
python scripts/analyze_non_overlapping_diagnostics.py
python scripts/analyze_signal_stability.py
python scripts/analyze_evidence_depth.py
```

Output: `output/regime-validation/evidence-depth-robustness.json`

Default regime depth floors are 10 full-period samples and 5 reserved-test
samples. They are diagnostic screens, not optimized thresholds. No positive
regime pattern is treated as trading eligibility. No AI final filter, model
or threshold fitting, scanner changes, options P&L, or orders are involved.


## Evidence lineage and population reconciliation (V16.19)

V16.19 reconciles the exact V16.14, V16.16, V16.17, and V16.18 JSON inputs.
It fingerprints each source report and checks baseline/seed selected-session
counts, source mapping, chronology, horizon spacing, and the chronological
80/20 reserved-test boundary.

Run after regenerating the four source reports:

```powershell
python scripts/reconcile_evidence_lineage.py
```

Output: `output/regime-validation/evidence-lineage-reconciliation.json`.
A mismatch is reported as `RECONCILIATION_REQUIRED`; PASS establishes
population and lineage consistency only. This remains research-only: no AI
final filter, model/threshold fitting, scanner changes, options P&L, or orders.


## AI final-filter shadow evaluation (V16.20)

V16.20 adds an isolated, disabled-by-default shadow-evaluation contract.
It records `APPROVE`, `REJECT`, or `INSUFFICIENT_EVIDENCE` with confidence
and reasons while preserving the deterministic decision. Shadow records cannot
change scanner eligibility or authorize orders. No provider is selected or
called by this increment; an evaluator must be explicitly injected, and
insufficient research evidence blocks the evaluator call.

Configure independently with:

```yaml
ai_shadow_evaluation:
  enabled: false
```

The separate JSONL sidecar writer is not read by the scanner. See
`docs/ai_final_filter_shadow_evaluation.md` and run
`python -m pytest -q tests/test_shadow_evaluation.py tests/test_intelligence.py`.
This is an evaluation boundary, not a production AI final filter, options P&L
validation, or authorization to trade.

## AI shadow integration (V16.21)

V16.21 wires the opt-in shadow evaluator into scan orchestration after
technical and Quant enrichment. It reviews technically qualified setups only
when Quant inputs are complete and strategy-policy context is present. The
existing Gemini fast-tier client is used only when
`ai_shadow_evaluation.enabled: true`; the setting remains false by default.

Shadow opinions are included in the report and appended to a separate JSONL
sidecar. They never change deterministic eligibility, ranking, options
selection, risk controls, or order routing. Options are marked
`NOT_INTEGRATED`; no options suitability or profitability is inferred.
See `docs/ai_final_filter_shadow_evaluation.md` for the evidence gate and
validation commands.
