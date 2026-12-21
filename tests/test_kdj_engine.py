
import numpy as np
import pandas as pd
import pytest

from scangrok.scanner.kdj_engine import calculate_kdj


def sample_data():
    index = pd.RangeIndex(40)

    close = pd.Series(
        np.linspace(100, 120, 40), index=index
    )
    high = close + 2
    low = close - 2

    return high, low, close


def test_kdj_columns():
    high, low, close = sample_data()
    result = calculate_kdj(high, low, close)

    assert list(result.columns) == [
        "RSV", "K", "D", "J",
        "BULLISH_CROSS", "BEARISH_CROSS"
    ]


def test_kdj_values_are_valid():
    high, low, close = sample_data()
    result = calculate_kdj(high, low, close)

    for column in ["RSV", "K", "D"]:
        assert result[column].dropna().between(0, 100).all()


def test_j_formula():
    high, low, close = sample_data()
    result = calculate_kdj(high, low, close)

    valid = result["K"].notna()

    expected = (
        3 * result.loc[valid, "K"]
        - 2 * result.loc[valid, "D"]
    )

    assert np.allclose(result.loc[valid, "J"], expected)


def test_insufficient_history():
    high = pd.Series([101, 102, 103])
    low = pd.Series([99, 100, 101])
    close = pd.Series([100, 101, 102])

    result = calculate_kdj(high, low, close)

    assert result["K"].isna().all()


def test_flat_price_range():
    close = pd.Series([100.0] * 30)
    high = close.copy()
    low = close.copy()

    result = calculate_kdj(high, low, close)

    assert result["RSV"].dropna().eq(50).all()


def test_missing_data_rejected():
    high, low, close = sample_data()
    close.iloc[10] = np.nan

    with pytest.raises(ValueError):
        calculate_kdj(high, low, close)


def test_invalid_period():
    high, low, close = sample_data()

    with pytest.raises(ValueError):
        calculate_kdj(high, low, close, period=0)


def test_ohlc_relationship():
    high, low, close = sample_data()
    high.iloc[10] = 90

    with pytest.raises(ValueError):
        calculate_kdj(high, low, close)
