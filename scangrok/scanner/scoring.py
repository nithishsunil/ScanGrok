
"""Deterministic quantitative candidate scoring."""

from collections.abc import Mapping
from dataclasses import dataclass
from math import isfinite


DEFAULT_WEIGHTS = {
    "relative_strength": 30.0,
    "setup_quality": 25.0,
    "trend_strength": 20.0,
    "relative_volume": 15.0,
    "liquidity": 10.0,
}


@dataclass(frozen=True)
class ScoreResult:
    score: float | None
    factor_scores: dict[str, float | None]
    missing_factors: tuple[str, ...]
    classification: str
    complete: bool


def _validate_weights(weights: Mapping[str, float]) -> None:
    if set(weights) != set(DEFAULT_WEIGHTS):
        raise ValueError("Weights must contain exactly the five scoring factors.")

    values = list(weights.values())

    if any(not isfinite(v) or v < 0 for v in values):
        raise ValueError("Weights must be finite and non-negative.")

    if abs(sum(values) - 100.0) > 1e-9:
        raise ValueError("Scoring weights must total 100.")


def _classification(score: float) -> str:
    if score >= 85:
        return "HIGH_QUALITY"
    if score >= 75:
        return "QUALIFIED"
    if score >= 65:
        return "WATCHLIST"
    return "REJECT"


def score_candidate(
    factors: Mapping[str, float | None],
    weights: Mapping[str, float] | None = None,
) -> ScoreResult:
    """Calculate a weighted score from five normalized 0-100 factors.

    Missing or invalid factors produce an incomplete result.
    Scores are never inflated by redistributing missing weights.
    """

    selected_weights = dict(weights or DEFAULT_WEIGHTS)
    _validate_weights(selected_weights)

    factor_scores: dict[str, float | None] = {}
    missing: list[str] = []

    for name in selected_weights:
        value = factors.get(name)

        if value is None:
            factor_scores[name] = None
            missing.append(name)
            continue

        try:
            numeric_value = float(value)
        except (TypeError, ValueError):
            factor_scores[name] = None
            missing.append(name)
            continue

        if not isfinite(numeric_value) or not 0 <= numeric_value <= 100:
            factor_scores[name] = None
            missing.append(name)
            continue

        factor_scores[name] = numeric_value

    if missing:
        return ScoreResult(
            score=None,
            factor_scores=factor_scores,
            missing_factors=tuple(missing),
            classification="INCOMPLETE",
            complete=False,
        )

    total = sum(
        factor_scores[name] * selected_weights[name] / 100.0
        for name in selected_weights
    )

    rounded_score = round(total, 2)

    return ScoreResult(
        score=rounded_score,
        factor_scores=factor_scores,
        missing_factors=(),
        classification=_classification(rounded_score),
        complete=True,
    )


def rank_candidates(
    candidates: Mapping[str, ScoreResult],
) -> dict[str, list[tuple[str, float]]]:
    """Rank complete candidates separately by bullish and bearish direction.

    Candidate IDs should be unique within each direction, e.g. AAPL_BULLISH.
    Direction is supplied as part of the candidate ID.
    """

    ranked: dict[str, list[tuple[str, float]]] = {
        "bullish": [],
        "bearish": [],
    }

    for candidate_id, result in candidates.items():
        if not result.complete or result.score is None:
            continue

        upper_id = candidate_id.upper()

        if upper_id.endswith("_BULLISH"):
            ranked["bullish"].append((candidate_id, result.score))
        elif upper_id.endswith("_BEARISH"):
            ranked["bearish"].append((candidate_id, result.score))

    for direction, candidates_for_direction in ranked.items():
        candidates_for_direction.sort(
            key=lambda item: (-item[1], item[0])
    )

    return ranked
