
"""Coordinate multi-ticker, dual-style technical scans."""

from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import date
from decimal import Decimal

import pandas as pd

from scangrok.options.chain_validator import OptionEligibilityConfig
from scangrok.data.config_loader import load_settings
from scangrok.options.strategy_selector import (
    OptionsChainProvider,
    QualifiedOptionsBatch,
    evaluate_qualified_setups,
)
from scangrok.scanner.strategy_policy import evaluate_strategy_policy
from scangrok.scanner.dual_style_engine import (
    Direction,
    SetupResult,
    SetupStatus,
    TradeStyle,
    scan_ticker,
)

STATUS_PRIORITY = {
    SetupStatus.QUALIFIED: 0,
    SetupStatus.WATCHLIST: 1,
    SetupStatus.NO_SETUP: 2,
    SetupStatus.INSUFFICIENT_DATA: 3,
}

STYLE_PRIORITY = {
    TradeStyle.SHORT_TERM: 0,
    TradeStyle.SWING: 1,
}

DIRECTION_PRIORITY = {
    Direction.BULLISH: 0,
    Direction.BEARISH: 1,
}


@dataclass(frozen=True)
class ScanBatch:
    """Combined results from a multi-ticker scan."""

    results: tuple[SetupResult, ...]
    errors: dict[str, str]
    tickers_submitted: int
    tickers_scanned: int

    @property
    def qualified(self) -> tuple[SetupResult, ...]:
        return tuple(
            result for result in self.results
            if result.status == SetupStatus.QUALIFIED
        )

    @property
    def watchlist(self) -> tuple[SetupResult, ...]:
        return tuple(
            result for result in self.results
            if result.status == SetupStatus.WATCHLIST
        )

    @property
    def no_setup(self) -> tuple[SetupResult, ...]:
        return tuple(
            result for result in self.results
            if result.status == SetupStatus.NO_SETUP
        )

    @property
    def insufficient_data(self) -> tuple[SetupResult, ...]:
        return tuple(
            result for result in self.results
            if result.status == SetupStatus.INSUFFICIENT_DATA
        )


def _result_sort_key(result: SetupResult) -> tuple:
    """Sort by qualification, then style, direction and ticker."""

    return (
        STATUS_PRIORITY[result.status],
        STYLE_PRIORITY[result.style],
        DIRECTION_PRIORITY[result.direction],
        result.ticker,
    )


def scan_watchlist(
    watchlist: Mapping[str, Mapping[TradeStyle, pd.DataFrame]],
    *,
    spy_daily_data: pd.DataFrame | None = None,
    vix_daily_data: pd.DataFrame | None = None,
    strategy_policy_settings: Mapping[str, object] | None = None,
) -> ScanBatch:
    """Scan all supplied tickers using both trading styles.

    Each ticker maps to its own short-term and swing OHLC datasets.

    A ticker-level ValueError is captured without stopping the
    remaining watchlist. Results are sorted by qualification status.
    """

    if not isinstance(watchlist, Mapping):
        raise TypeError("Watchlist must be a ticker-to-datasets mapping.")

    normalized_watchlist = {}

    for ticker, datasets in watchlist.items():
        if not isinstance(ticker, str) or not ticker.strip():
            raise ValueError("Every watchlist ticker must be a non-empty string.")

        normalized_ticker = ticker.strip().upper()

        if normalized_ticker in normalized_watchlist:
            raise ValueError(
                f"Duplicate ticker after normalization: {normalized_ticker}"
            )

        normalized_watchlist[normalized_ticker] = datasets

    results = []
    errors = {}

    for ticker, datasets in normalized_watchlist.items():
        try:
            ticker_results = scan_ticker(
                ticker=ticker,
                datasets=datasets,
            )
            policy_settings = strategy_policy_settings or {}
            stock_daily = datasets.get(TradeStyle.SWING)
            ticker_results = [
                replace(
                    result,
                    strategy_policy=evaluate_strategy_policy(
                        spy_daily_data, stock_daily, result.direction.value,
                        settings=policy_settings,
                        vix_daily=vix_daily_data,
                    ),
                )
                for result in ticker_results
            ]
            results.extend(ticker_results)

        except (ValueError, TypeError, KeyError) as exc:
            errors[ticker] = str(exc)

    results.sort(key=_result_sort_key)

    return ScanBatch(
        results=tuple(results),
        errors=errors,
        tickers_submitted=len(normalized_watchlist),
        tickers_scanned=len(normalized_watchlist) - len(errors),
    )



def evaluate_scan_options(
    batch: ScanBatch,
    provider: OptionsChainProvider,
    *,
    config: OptionEligibilityConfig | None = None,
    min_reward_risk_ratio: Decimal = Decimal("1.5"),
    max_risk_per_trade: Decimal | None = None,
    as_of_date: date | None = None,
    instrument_type: str | None = None,
    settings: Mapping[str, object] | None = None,
) -> QualifiedOptionsBatch:
    """Evaluate option structures only for technically QUALIFIED scan results.

    The technical scan remains independent of brokerage availability. Call this
    enrichment step when read-only options data is configured and available.
    """
    if not isinstance(batch, ScanBatch):
        raise TypeError("batch must be a ScanBatch.")
    if settings is None:
        settings = load_settings()
    if not isinstance(settings, Mapping):
        raise TypeError("settings must be a mapping.")
    options_settings = settings.get("options", {})
    if not isinstance(options_settings, Mapping):
        raise ValueError("settings.options must be a mapping.")
    eligibility_settings = options_settings.get("eligibility", {})
    provider_settings = options_settings.get("provider", {})
    brokerage_settings = settings.get("brokerage", {})
    if not isinstance(brokerage_settings, Mapping):
        raise ValueError("settings.brokerage must be a mapping.")
    risk_settings = brokerage_settings.get("risk_limits", {})
    if not isinstance(risk_settings, Mapping):
        raise ValueError("settings.brokerage.risk_limits must be a mapping.")
    if max_risk_per_trade is None and "max_risk_per_trade" in risk_settings:
        max_risk_per_trade = Decimal(str(risk_settings["max_risk_per_trade"]))
    if not isinstance(eligibility_settings, Mapping):
        raise ValueError("settings.options.eligibility must be a mapping.")
    if not isinstance(provider_settings, Mapping):
        raise ValueError("settings.options.provider must be a mapping.")
    if not provider_settings.get("enabled", True):
        raise ValueError("Options provider is disabled in settings.")
    if config is None:
        config = OptionEligibilityConfig.from_mapping(eligibility_settings)
    if "min_reward_risk_ratio" in options_settings:
        min_reward_risk_ratio = Decimal(
            str(options_settings["min_reward_risk_ratio"])
        )
    if instrument_type is None:
            instrument_type = str(provider_settings.get("instrument_type", "EQUITY"))
    if instrument_type is None:
        instrument_type = "EQUITY"
    if max_risk_per_trade is None:
        raise ValueError("brokerage.risk_limits.max_risk_per_trade is required in settings.")
    def strategy_allowed(setup: SetupResult) -> bool:
        policy = setup.strategy_policy or {}
        allowed = set(policy.get("allowed_strategies") or [])
        directional_strategy = (
            "BULL_CALL_DEBIT_SPREAD" if setup.direction == Direction.BULLISH
            else "BEAR_PUT_DEBIT_SPREAD"
        )
        return (
            policy.get("status") == "APPROVED_DIRECTIONAL"
            and directional_strategy in allowed
        )

    regime_approved = tuple(
        setup for setup in batch.qualified if strategy_allowed(setup)
    )
    return evaluate_qualified_setups(
        regime_approved,
        provider,
        config=config,
        min_reward_risk_ratio=min_reward_risk_ratio,
        max_risk_per_trade=max_risk_per_trade,
        as_of_date=as_of_date,
        instrument_type=instrument_type,
    )
