"""Tests for the deterministic equity tradeability engine."""

from datetime import UTC, datetime, timedelta

import pytest

from scangrok.scanner.tradeability_engine import (
    QuoteSnapshot,
    TradeabilityConfig,
    TradeabilityStatus,
    evaluate_quote,
    filter_tradeable_tickers,
)

NOW = datetime(2026, 12, 22, 17, 0, tzinfo=UTC)


def make_quote(
    ticker="AAPL",
    *,
    price=150.0,
    dollar_volume=50_000_000.0,
    timestamp=NOW,
):
    return QuoteSnapshot(
        ticker=ticker,
        last_price=price,
        average_daily_dollar_volume=dollar_volume,
        timestamp=timestamp,
    )


def test_default_thresholds():
    config = TradeabilityConfig()
    assert config.min_share_price == 10.0
    assert config.min_average_daily_dollar_volume == 20_000_000.0
    assert config.max_quote_age_seconds == 300.0


@pytest.mark.parametrize(
    "field,value",
    [
        ("min_share_price", 0),
        ("min_share_price", float("nan")),
        ("min_average_daily_dollar_volume", -1),
        ("max_quote_age_seconds", float("inf")),
        ("max_quote_age_seconds", True),
    ],
)
def test_invalid_config_rejected(field, value):
    with pytest.raises(ValueError):
        TradeabilityConfig(**{field: value})


def test_tradeable_quote_passes():
    result = evaluate_quote("aapl", make_quote(), now=NOW)
    assert result.ticker == "AAPL"
    assert result.status == TradeabilityStatus.TRADEABLE
    assert result.reasons == ()
    assert result.quote_age_seconds == 0


def test_price_below_minimum_rejected():
    result = evaluate_quote("AAPL", make_quote(price=9.99), now=NOW)
    assert result.status == TradeabilityStatus.REJECTED
    assert "price_below_minimum" in result.reasons


def test_dollar_volume_below_minimum_rejected():
    result = evaluate_quote(
        "AAPL",
        make_quote(dollar_volume=19_999_999),
        now=NOW,
    )
    assert result.status == TradeabilityStatus.REJECTED
    assert "average_dollar_volume_below_minimum" in result.reasons


def test_exact_thresholds_pass():
    result = evaluate_quote(
        "AAPL",
        make_quote(price=10, dollar_volume=20_000_000),
        now=NOW,
    )
    assert result.is_tradeable


def test_stale_quote_rejected():
    result = evaluate_quote(
        "AAPL",
        make_quote(timestamp=NOW - timedelta(seconds=301)),
        now=NOW,
    )
    assert "quote_stale" in result.reasons


def test_quote_at_maximum_age_passes():
    result = evaluate_quote(
        "AAPL",
        make_quote(timestamp=NOW - timedelta(seconds=300)),
        now=NOW,
    )
    assert result.is_tradeable


def test_missing_quote_rejected():
    result = evaluate_quote("AAPL", None, now=NOW)
    assert result.reasons == ("quote_missing",)


def test_missing_timestamp_rejected():
    result = evaluate_quote(
        "AAPL",
        make_quote(timestamp=None),
        now=NOW,
    )
    assert "quote_timestamp_missing" in result.reasons


def test_naive_timestamp_rejected():
    naive = datetime(2026, 12, 22, 17, 0)
    result = evaluate_quote(
        "AAPL",
        make_quote(timestamp=naive),
        now=NOW,
    )
    assert "quote_timestamp_timezone_missing" in result.reasons


def test_future_timestamp_rejected():
    result = evaluate_quote(
        "AAPL",
        make_quote(timestamp=NOW + timedelta(seconds=1)),
        now=NOW,
    )
    assert "quote_timestamp_in_future" in result.reasons


@pytest.mark.parametrize(
    "price",
    [None, 0, -1, float("nan"), float("inf")],
)
def test_invalid_price_rejected(price):
    result = evaluate_quote(
        "AAPL",
        make_quote(price=price),
        now=NOW,
    )
    assert "price_missing_or_invalid" in result.reasons


@pytest.mark.parametrize(
    "dollar_volume",
    [None, -1, float("nan"), float("inf")],
)
def test_invalid_dollar_volume_rejected(dollar_volume):
    result = evaluate_quote(
        "AAPL",
        make_quote(dollar_volume=dollar_volume),
        now=NOW,
    )
    assert "average_dollar_volume_missing_or_invalid" in result.reasons


def test_multiple_rejection_reasons_are_preserved():
    result = evaluate_quote(
        "AAPL",
        make_quote(
            price=5,
            dollar_volume=1_000_000,
            timestamp=NOW - timedelta(minutes=10),
        ),
        now=NOW,
    )
    assert set(result.reasons) == {
        "quote_stale",
        "price_below_minimum",
        "average_dollar_volume_below_minimum",
    }


def test_filter_preserves_order_and_rejection_reasons():
    quotes = {
        "AAPL": make_quote("AAPL"),
        "MSFT": make_quote("MSFT", price=5),
        "NVDA": make_quote("NVDA", dollar_volume=1_000_000),
    }
    result = filter_tradeable_tickers(
        ["AAPL", "MSFT", "NVDA", "TSLA"],
        quotes,
        now=NOW,
    )
    assert result.tradeable_tickers == ("AAPL",)
    assert [item.ticker for item in result.rejected] == [
        "MSFT",
        "NVDA",
        "TSLA",
    ]
    assert result.rejected[-1].reasons == ("quote_missing",)


def test_filter_normalizes_quote_keys():
    result = filter_tradeable_tickers(
        ["aapl"],
        {" aapl ": make_quote("AAPL")},
        now=NOW,
    )
    assert result.tradeable_tickers == ("AAPL",)


def test_duplicate_tickers_rejected():
    with pytest.raises(ValueError, match="Duplicate ticker"):
        filter_tradeable_tickers(
            ["AAPL", " aapl "],
            {},
            now=NOW,
        )


def test_duplicate_normalized_quote_keys_rejected():
    with pytest.raises(ValueError, match="Duplicate quote ticker"):
        filter_tradeable_tickers(
            ["AAPL"],
            {"AAPL": make_quote(), " aapl ": make_quote()},
            now=NOW,
        )


def test_naive_current_time_rejected():
    with pytest.raises(ValueError, match="timezone-aware"):
        evaluate_quote(
            "AAPL",
            make_quote(),
            now=datetime(2026, 12, 22, 17, 0),
        )


def test_invalid_ticker_sequence_rejected():
    with pytest.raises(TypeError, match="sequence"):
        filter_tradeable_tickers("AAPL", {}, now=NOW)


def test_quote_ticker_must_match_mapping_key():
    with pytest.raises(ValueError, match="does not match key"):
        filter_tradeable_tickers(
            ["AAPL"],
            {"AAPL": make_quote("MSFT")},
            now=NOW,
        )


def test_non_string_ticker_rejected():
    with pytest.raises(TypeError, match="Ticker must be a string"):
        evaluate_quote(123, make_quote(), now=NOW)
