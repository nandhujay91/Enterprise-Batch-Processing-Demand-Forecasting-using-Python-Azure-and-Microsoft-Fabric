"""Unit tests for baseline forecasting models."""

import pandas as pd
import pytest

from enterprise_batch_processing.forecasting.baselines import (
    CrostonSBAForecaster,
    NaiveForecaster,
    SeasonalNaiveForecaster,
)


@pytest.fixture
def training_data() -> pd.DataFrame:
    """Create sample monthly demand history."""
    return pd.DataFrame(
        {
            "product_key": [1, 1, 1, 2, 2],
            "month_start": pd.to_datetime(
                [
                    "2020-01-01",
                    "2020-02-01",
                    "2020-03-01",
                    "2020-01-01",
                    "2020-02-01",
                ]
            ),
            "monthly_units_sold": [100, 120, 90, 50, 70],
        }
    )


@pytest.fixture
def future_data() -> pd.DataFrame:
    """Create future product-month records."""
    return pd.DataFrame(
        {
            "product_key": [1, 2],
            "month_start": pd.to_datetime(["2020-04-01", "2020-03-01"]),
            "monthly_units_sold": [0, 0],
        }
    )


# ---------------------------------------------------------
# Naive forecasting tests
# ---------------------------------------------------------


def test_naive_forecast_uses_latest_training_demand(
    training_data: pd.DataFrame,
    future_data: pd.DataFrame,
) -> None:
    model = NaiveForecaster()
    model.fit(training_data)

    predictions = model.predict(future_data)

    assert predictions["forecast"].tolist() == [90.0, 70.0]


def test_naive_forecaster_requires_fit(
    future_data: pd.DataFrame,
) -> None:
    model = NaiveForecaster()

    with pytest.raises(RuntimeError, match="must be fitted"):
        model.predict(future_data)


# ---------------------------------------------------------
# Seasonal naive forecasting tests
# ---------------------------------------------------------


def test_seasonal_naive_uses_previous_year_demand() -> None:
    training = pd.DataFrame(
        {
            "product_key": [1, 1],
            "month_start": pd.to_datetime(["2020-01-01", "2021-01-01"]),
            "monthly_units_sold": [100, 150],
        }
    )

    future = pd.DataFrame(
        {
            "product_key": [1],
            "month_start": pd.to_datetime(["2021-01-01"]),
            "monthly_units_sold": [0],
        }
    )

    model = SeasonalNaiveForecaster()
    model.fit(training)

    predictions = model.predict(future)

    assert predictions["forecast"].iloc[0] == 100.0


def test_seasonal_naive_uses_naive_fallback() -> None:
    training = pd.DataFrame(
        {
            "product_key": [1],
            "month_start": pd.to_datetime(["2020-01-01"]),
            "monthly_units_sold": [100],
        }
    )

    future = pd.DataFrame(
        {
            "product_key": [1],
            "month_start": pd.to_datetime(["2020-02-01"]),
            "monthly_units_sold": [0],
        }
    )

    model = SeasonalNaiveForecaster()
    model.fit(training)

    predictions = model.predict(future)

    assert predictions["forecast"].iloc[0] == 100.0


def test_seasonal_forecaster_requires_fit(
    future_data: pd.DataFrame,
) -> None:
    model = SeasonalNaiveForecaster()

    with pytest.raises(RuntimeError, match="must be fitted"):
        model.predict(future_data)


def test_seasonal_forecaster_rejects_invalid_seasonal_period() -> None:
    with pytest.raises(ValueError, match="Seasonal period must be positive"):
        SeasonalNaiveForecaster(seasonal_period=0)


# ---------------------------------------------------------
# Croston-SBA forecasting tests
# ---------------------------------------------------------


def test_croston_sba_forecast_calculation() -> None:
    """Verify Croston-SBA forecast against a manual calculation."""
    training = pd.DataFrame(
        {
            "product_key": [1, 1, 1, 1, 1],
            "month_start": pd.date_range(
                "2020-01-01",
                periods=5,
                freq="MS",
            ),
            "monthly_units_sold": [10, 0, 20, 0, 30],
        }
    )

    future = pd.DataFrame(
        {
            "product_key": [1],
            "month_start": pd.to_datetime(["2020-06-01"]),
        }
    )

    alpha = 0.1

    # Initial values:
    # First demand = 10
    # Initial interval = 1
    z = 10.0
    p = 1.0

    # Second demand event:
    z = alpha * 20 + (1 - alpha) * z
    p = alpha * 2 + (1 - alpha) * p

    # Third demand event:
    z = alpha * 30 + (1 - alpha) * z
    p = alpha * 2 + (1 - alpha) * p

    expected_forecast = (1 - alpha / 2) * z / p

    model = CrostonSBAForecaster(alpha=alpha)
    model.fit(training)

    predictions = model.predict(future)

    assert predictions["forecast"].iloc[0] == pytest.approx(expected_forecast)


def test_croston_sba_handles_all_zero_demand() -> None:
    """Products with no observed demand should forecast zero."""
    training = pd.DataFrame(
        {
            "product_key": [1, 1, 1],
            "month_start": pd.date_range(
                "2020-01-01",
                periods=3,
                freq="MS",
            ),
            "monthly_units_sold": [0, 0, 0],
        }
    )

    future = pd.DataFrame(
        {
            "product_key": [1],
            "month_start": pd.to_datetime(["2020-04-01"]),
        }
    )

    model = CrostonSBAForecaster()
    model.fit(training)

    predictions = model.predict(future)

    assert predictions["forecast"].iloc[0] == 0.0


def test_croston_sba_handles_single_non_zero_demand() -> None:
    """A single demand event should produce a valid forecast."""
    training = pd.DataFrame(
        {
            "product_key": [1, 1, 1],
            "month_start": pd.date_range(
                "2020-01-01",
                periods=3,
                freq="MS",
            ),
            "monthly_units_sold": [0, 30, 0],
        }
    )

    future = pd.DataFrame(
        {
            "product_key": [1],
            "month_start": pd.to_datetime(["2020-04-01"]),
        }
    )

    model = CrostonSBAForecaster(alpha=0.1)
    model.fit(training)

    predictions = model.predict(future)

    expected_forecast = (1 - 0.1 / 2) * 30 / 2

    assert predictions["forecast"].iloc[0] == pytest.approx(expected_forecast)


def test_croston_sba_requires_fit(
    future_data: pd.DataFrame,
) -> None:
    model = CrostonSBAForecaster()

    with pytest.raises(RuntimeError, match="must be fitted"):
        model.predict(future_data)


@pytest.mark.parametrize("alpha", [0, -0.1, 1.1, 2])
def test_croston_sba_rejects_invalid_alpha(alpha: float) -> None:
    with pytest.raises(ValueError, match="Alpha must be greater"):
        CrostonSBAForecaster(alpha=alpha)


def test_croston_sba_rejects_missing_columns() -> None:
    invalid_data = pd.DataFrame(
        {
            "product_key": [1],
            "monthly_units_sold": [100],
        }
    )

    model = CrostonSBAForecaster()

    with pytest.raises(ValueError, match="Missing required columns"):
        model.fit(invalid_data)


def test_croston_sba_rejects_negative_demand() -> None:
    training = pd.DataFrame(
        {
            "product_key": [1],
            "month_start": pd.to_datetime(["2020-01-01"]),
            "monthly_units_sold": [-10],
        }
    )

    model = CrostonSBAForecaster()

    with pytest.raises(ValueError, match="cannot be negative"):
        model.fit(training)


def test_croston_sba_rejects_missing_demand() -> None:
    training = pd.DataFrame(
        {
            "product_key": [1],
            "month_start": pd.to_datetime(["2020-01-01"]),
            "monthly_units_sold": [float("nan")],
        }
    )

    model = CrostonSBAForecaster()

    with pytest.raises(ValueError, match="cannot contain missing values"):
        model.fit(training)


def test_croston_sba_rejects_duplicate_product_month() -> None:
    training = pd.DataFrame(
        {
            "product_key": [1, 1],
            "month_start": pd.to_datetime(["2020-01-01", "2020-01-01"]),
            "monthly_units_sold": [10, 20],
        }
    )

    model = CrostonSBAForecaster()

    with pytest.raises(ValueError, match="Duplicate product-month"):
        model.fit(training)


# ---------------------------------------------------------
# Shared input validation tests
# ---------------------------------------------------------


def test_naive_forecaster_rejects_missing_columns() -> None:
    invalid_data = pd.DataFrame({"product_key": [1], "monthly_units_sold": [100]})

    model = NaiveForecaster()

    with pytest.raises(ValueError, match="Missing required columns"):
        model.fit(invalid_data)
