"""ScanGrok command-line entry point."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from scangrok.application import run_scan


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="scangrok",
        description="Run ScanGrok technical scans using Yahoo Finance OHLC.",
    )
    parser.add_argument("--settings", default="config/settings.yaml")
    parser.add_argument("--env", default=".env")
    parser.add_argument("--output-dir", default="output/reports")
    parser.add_argument(
        "--formats",
        default="json,csv,html",
        help="Comma-separated report formats: json,csv,html",
    )
    parser.add_argument(
        "--tickers",
        help="Optional comma-separated ticker override; bypasses universe refresh.",
    )
    parser.add_argument("--max-tickers", type=int)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    tickers = (
        [item.strip().upper() for item in args.tickers.split(",") if item.strip()]
        if args.tickers
        else None
    )
    formats = tuple(
        item.strip().lower()
        for item in args.formats.split(",")
        if item.strip()
    )
    try:
        result = run_scan(
            settings_path=args.settings,
            env_path=args.env,
            output_dir=args.output_dir,
            formats=formats,
            tickers=tickers,
            max_tickers=args.max_tickers,
        )
    except (OSError, TypeError, ValueError, RuntimeError) as exc:
        print(f"ScanGrok failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2

    summary = result.report["summary"]
    print(
        "Scan complete: "
        f"{summary['tickers_scanned']}/{summary['tickers_submitted']} tickers, "
        f"{summary['setups_total']} setups, "
        f"{summary['qualified']} qualified, "
        f"{summary['watchlist']} watchlist."
    )
    for file_format, path in result.report_paths.items():
        print(f"{file_format.upper()} report: {path}")
    for warning in result.warnings:
        print(f"WARNING: {warning}", file=sys.stderr)
    for ticker, message in result.data_errors.items():
        print(f"DATA ERROR {ticker}: {message}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
