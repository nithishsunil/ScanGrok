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
