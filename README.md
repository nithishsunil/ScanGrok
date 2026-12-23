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
