"""Unit tests for forecasting evaluation metrics."""

import math

import pandas as pd
import pytest

from enterprise_batch_processing.forecasting.evaluation import (
    calculate_forecasting_metrics,
)


def test_calculates_forecasting_metrics() -> None:
    actual = pd.Series([100.0, 200.0, 300.0])
    predicted = pd.Series([110.0, 180.0, 330.0])

    metrics = calculate_forecasting_metrics(actual, predicted)

    assert metrics["MAE"] == pytest.approx(20.0)
    assert metrics["RMSE"] == pytest.approx(math.sqrt(466.6666667))
    assert metrics["WAPE"] == pytest.approx(10.0)


def test_handles_zero_actual_demand() -> None:
    actual = pd.Series([0.0, 0.0])
    predicted = pd.Series([0.0, 0.0])

    metrics = calculate_forecasting_metrics(actual, predicted)

    assert metrics["MAE"] == 0.0
    assert metrics["RMSE"] == 0.0
    assert math.isnan(metrics["WAPE"])


def test_rejects_different_lengths() -> None:
    actual = pd.Series([100.0, 200.0])
    predicted = pd.Series([100.0])

    with pytest.raises(ValueError, match="equal length"):
        calculate_forecasting_metrics(actual, predicted)


def test_rejects_empty_data() -> None:
    actual = pd.Series(dtype=float)
    predicted = pd.Series(dtype=float)

    with pytest.raises(ValueError, match="cannot be empty"):
        calculate_forecasting_metrics(actual, predicted)


def test_rejects_negative_demand() -> None:
    actual = pd.Series([100.0, -20.0])
    predicted = pd.Series([100.0, 20.0])

    with pytest.raises(ValueError, match="cannot be negative"):
        calculate_forecasting_metrics(actual, predicted)


def test_rejects_non_finite_values() -> None:
    actual = pd.Series([100.0, float("nan")])
    predicted = pd.Series([100.0, 120.0])

    with pytest.raises(ValueError, match="non-finite"):
        calculate_forecasting_metrics(actual, predicted)
