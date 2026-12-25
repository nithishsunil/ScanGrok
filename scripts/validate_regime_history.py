"""Run a historical walk-forward validation using Yahoo daily OHLC."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from scangrok.data.config_loader import load_settings
from scangrok.market.yahoo_ohlc_provider import YahooOHLCProvider
from scangrok.research.regime_validation import validate_regime_walk_forward


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate fixed SPY/stock ADX and VIX regime thresholds against "
            "subsequent daily market outcomes. Research only; no orders."
        )
    )
    parser.add_argument("--tickers", default="AAPL,MSFT,NVDA")
    parser.add_argument("--period", choices=("2y", "5y", "10y"), default="5y")
    parser.add_argument("--horizons", default="5,10,20")
    parser.add_argument("--min-history-sessions", type=int, default=55)
    parser.add_argument("--settings", default="config/settings.yaml")
    parser.add_argument("--env", default=".env")
    parser.add_argument("--output-dir", default="output/regime-validation")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    tickers = list(dict.fromkeys(
        item.strip().upper() for item in args.tickers.split(",") if item.strip()
    ))
    if not tickers:
        print("At least one ticker is required.", file=sys.stderr)
        return 2
    try:
        horizons = tuple(
            int(item.strip()) for item in args.horizons.split(",") if item.strip()
        )
        if not horizons:
            raise ValueError("At least one forward horizon is required.")
        settings = load_settings(settings_path=args.settings, env_path=args.env)
        policy_settings = settings.get("strategy_policy", {})
        provider = YahooOHLCProvider(daily_period=args.period)
        spy = provider.fetch_daily("SPY")
        try:
            vix = provider.fetch_daily("^VIX")
            print("VIX history loaded.")
        except Exception as exc:  # noqa: BLE001 - validation reports pending VIX state
            vix = None
            print(
                f"WARNING: VIX history unavailable: {type(exc).__name__}: {exc}",
                file=sys.stderr,
            )

        results = {}
        errors = {}
        for ticker in tickers:
            try:
                stock = provider.fetch_daily(ticker)
                result = validate_regime_walk_forward(
                    spy,
                    stock,
                    vix_daily=vix,
                    settings=policy_settings,
                    horizons=horizons,
                    min_history_sessions=args.min_history_sessions,
                )
                result["ticker"] = ticker
                result["history_period"] = args.period
                result["stock_history_start"] = stock.index.min().isoformat()
                result["stock_history_end"] = stock.index.max().isoformat()
                results[ticker] = result
                print(
                    f"{ticker}: {result['decision_samples']} decisions; "
                    f"5-session directional hit rate="
                    f"{result['horizons'].get('5', {}).get('directional_hit_rate_pct')}"
                )
            except Exception as exc:  # noqa: BLE001 - isolate ticker data failures
                errors[ticker] = f"{type(exc).__name__}: {exc}"
                print(f"ERROR {ticker}: {errors[ticker]}", file=sys.stderr)

        output = Path(args.output_dir)
        output.mkdir(parents=True, exist_ok=True)
        destination = output / "regime-walk-forward.json"
        payload = {
            "version": "V16.14",
            "research_only": True,
            "orders_placed": False,
            "provider": provider.provider_name,
            "benchmark": "SPY",
            "volatility_benchmark": "^VIX",
            "period": args.period,
            "horizons": list(horizons),
            "results": results,
            "errors": errors,
        }
        destination.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
        print(f"Validation report: {destination}")
        return 0 if results else 2
    except (OSError, TypeError, ValueError, RuntimeError) as exc:
        print(f"Regime validation failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
