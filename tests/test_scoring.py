
import pytest

from scangrok.scanner.scoring import (
    DEFAULT_WEIGHTS,
    rank_candidates,
    score_candidate,
)


def valid_factors(value=80.0):
    return {name: value for name in DEFAULT_WEIGHTS}


def test_weights_total_100():
    assert sum(DEFAULT_WEIGHTS.values()) == 100


def test_perfect_score():
    result = score_candidate(valid_factors(100))

    assert result.score == 100
    assert result.classification == "HIGH_QUALITY"
    assert result.complete is True


def test_zero_score():
    result = score_candidate(valid_factors(0))

    assert result.score == 0
    assert result.classification == "REJECT"


def test_weighted_score():
    factors = {
        "relative_strength": 90,
        "setup_quality": 80,
        "trend_strength": 70,
        "relative_volume": 60,
        "liquidity": 50,
    }

    result = score_candidate(factors)

    expected = (
        90 * 0.30
        + 80 * 0.25
        + 70 * 0.20
        + 60 * 0.15
        + 50 * 0.10
    )

    assert result.score == expected


def test_missing_factor_returns_incomplete():
    factors = valid_factors()
    factors["liquidity"] = None

    result = score_candidate(factors)

    assert result.score is None
    assert result.complete is False
    assert result.classification == "INCOMPLETE"
    assert result.missing_factors == ("liquidity",)


@pytest.mark.parametrize("value", [-1, 101, float("nan"), float("inf")])
def test_invalid_factor_rejected(value):
    factors = valid_factors()
    factors["trend_strength"] = value

    result = score_candidate(factors)

    assert result.score is None
    assert result.complete is False


def test_invalid_weights_rejected():
    weights = dict(DEFAULT_WEIGHTS)
    weights["liquidity"] = 20

    with pytest.raises(ValueError):
        score_candidate(valid_factors(), weights)


def test_qualified_classification():
    result = score_candidate(valid_factors(80))

    assert result.classification == "QUALIFIED"


def test_watchlist_classification():
    result = score_candidate(valid_factors(70))

    assert result.classification == "WATCHLIST"


def test_directional_ranking():
    candidates = {
        "AAPL_BULLISH": score_candidate(valid_factors(90)),
        "MSFT_BULLISH": score_candidate(valid_factors(80)),
        "NVDA_BEARISH": score_candidate(valid_factors(95)),
        "AMD_BEARISH": score_candidate(valid_factors(75)),
    }

    ranked = rank_candidates(candidates)

    assert ranked["bullish"][0][0] == "AAPL_BULLISH"
    assert ranked["bearish"][0][0] == "NVDA_BEARISH"


def test_incomplete_candidate_not_ranked():
    factors = valid_factors()
    factors["liquidity"] = None

    candidates = {
        "AAPL_BULLISH": score_candidate(factors),
    }

    ranked = rank_candidates(candidates)

    assert ranked["bullish"] == []
