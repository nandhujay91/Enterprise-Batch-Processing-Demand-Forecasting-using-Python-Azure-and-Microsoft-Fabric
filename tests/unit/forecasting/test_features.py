"""Unit tests for monthly demand feature engineering."""

import pandas as pd
import pytest

from enterprise_batch_processing.forecasting.features import (
    DemandFeatureEngineer,
)


@pytest.fixture
def sample_demand() -> pd.DataFrame:
    """Create sample monthly demand for two products."""

    return pd.DataFrame(
        {
            "product_key": [1] * 6 + [2] * 6,
            "month_start": list(pd.date_range("2020-01-01", periods=6, freq="MS")) * 2,
            "monthly_units_sold": [
                10,
                20,
                30,
                40,
                50,
                60,
                100,
                200,
                300,
                400,
                500,
                600,
            ],
        }
    )


def test_generates_lag_features(sample_demand: pd.DataFrame) -> None:
    engineer = DemandFeatureEngineer()

    result = engineer.transform(sample_demand)

    product_one = result[result["product_key"] == 1].reset_index(drop=True)

    assert pd.isna(product_one.loc[0, "lag_1"])
    assert product_one.loc[1, "lag_1"] == 10
    assert product_one.loc[2, "lag_1"] == 20
    assert product_one.loc[3, "lag_2"] == 20
    assert product_one.loc[5, "lag_3"] == 30


def test_generates_rolling_mean_features(
    sample_demand: pd.DataFrame,
) -> None:
    engineer = DemandFeatureEngineer()

    result = engineer.transform(sample_demand)

    product_one = result[result["product_key"] == 1].reset_index(drop=True)

    assert pd.isna(product_one.loc[2, "rolling_mean_3"])
    assert product_one.loc[3, "rolling_mean_3"] == 20
    assert product_one.loc[4, "rolling_mean_3"] == 30
    assert product_one.loc[5, "rolling_mean_3"] == 40


def test_rolling_features_exclude_current_month_demand(
    sample_demand: pd.DataFrame,
) -> None:
    engineer = DemandFeatureEngineer()

    result = engineer.transform(sample_demand)

    product_one = result[result["product_key"] == 1].reset_index(drop=True)

    # April rolling mean uses January, February and March.
    assert product_one.loc[3, "rolling_mean_3"] == pytest.approx((10 + 20 + 30) / 3)


def test_features_are_calculated_independently_per_product(
    sample_demand: pd.DataFrame,
) -> None:
    engineer = DemandFeatureEngineer()

    result = engineer.transform(sample_demand)

    product_two = result[result["product_key"] == 2].reset_index(drop=True)

    assert pd.isna(product_two.loc[0, "lag_1"])
    assert product_two.loc[1, "lag_1"] == 100
    assert product_two.loc[3, "rolling_mean_3"] == 200


def test_sorts_products_chronologically(
    sample_demand: pd.DataFrame,
) -> None:
    engineer = DemandFeatureEngineer()

    shuffled = sample_demand.sample(frac=1, random_state=42)

    result = engineer.transform(shuffled)

    assert (
        result.groupby("product_key")["month_start"]
        .apply(lambda dates: dates.is_monotonic_increasing)
        .all()
    )


def test_generates_calendar_features(
    sample_demand: pd.DataFrame,
) -> None:
    engineer = DemandFeatureEngineer()

    result = engineer.transform(sample_demand)

    assert result.loc[0, "year"] == 2020
    assert result.loc[0, "month"] == 1
    assert result.loc[11, "month"] == 6


def test_rejects_empty_dataset() -> None:
    engineer = DemandFeatureEngineer()

    data = pd.DataFrame(
        columns=[
            "product_key",
            "month_start",
            "monthly_units_sold",
        ]
    )

    with pytest.raises(ValueError, match="cannot be empty"):
        engineer.transform(data)


def test_rejects_missing_required_columns() -> None:
    engineer = DemandFeatureEngineer()

    data = pd.DataFrame(
        {
            "product_key": [1],
            "month_start": pd.to_datetime(["2020-01-01"]),
        }
    )

    with pytest.raises(ValueError, match="Missing required columns"):
        engineer.transform(data)


def test_rejects_duplicate_product_months() -> None:
    engineer = DemandFeatureEngineer()

    data = pd.DataFrame(
        {
            "product_key": [1, 1],
            "month_start": pd.to_datetime(["2020-01-01", "2020-01-01"]),
            "monthly_units_sold": [10, 20],
        }
    )

    with pytest.raises(ValueError, match="Duplicate"):
        engineer.transform(data)


def test_rejects_negative_demand() -> None:
    engineer = DemandFeatureEngineer()

    data = pd.DataFrame(
        {
            "product_key": [1],
            "month_start": pd.to_datetime(["2020-01-01"]),
            "monthly_units_sold": [-10],
        }
    )

    with pytest.raises(ValueError, match="negative"):
        engineer.transform(data)


def test_generates_long_term_lag_features() -> None:
    engineer = DemandFeatureEngineer()

    data = pd.DataFrame(
        {
            "product_key": [1] * 13,
            "month_start": pd.date_range(
                "2020-01-01",
                periods=13,
                freq="MS",
            ),
            "monthly_units_sold": list(range(10, 140, 10)),
        }
    )

    result = engineer.transform(data)

    assert result.loc[6, "lag_6"] == 10
    assert result.loc[12, "lag_12"] == 10


def test_generates_six_month_rolling_mean() -> None:
    engineer = DemandFeatureEngineer()

    data = pd.DataFrame(
        {
            "product_key": [1] * 7,
            "month_start": pd.date_range(
                "2020-01-01",
                periods=7,
                freq="MS",
            ),
            "monthly_units_sold": [10, 20, 30, 40, 50, 60, 70],
        }
    )

    result = engineer.transform(data)

    assert pd.isna(result.loc[5, "rolling_mean_6"])
    assert result.loc[6, "rolling_mean_6"] == pytest.approx(35)


def test_generates_three_month_rolling_standard_deviation() -> None:
    engineer = DemandFeatureEngineer()

    data = pd.DataFrame(
        {
            "product_key": [1] * 4,
            "month_start": pd.date_range(
                "2020-01-01",
                periods=4,
                freq="MS",
            ),
            "monthly_units_sold": [10, 20, 30, 40],
        }
    )

    result = engineer.transform(data)

    expected = pd.Series([10, 20, 30]).std()

    assert result.loc[3, "rolling_std_3"] == pytest.approx(expected)


def test_rejects_missing_demand() -> None:
    engineer = DemandFeatureEngineer()

    data = pd.DataFrame(
        {
            "product_key": [1],
            "month_start": pd.to_datetime(["2020-01-01"]),
            "monthly_units_sold": [float("nan")],
        }
    )

    with pytest.raises(ValueError, match="missing values"):
        engineer.transform(data)


def test_rejects_missing_product_identifier() -> None:
    engineer = DemandFeatureEngineer()

    data = pd.DataFrame(
        {
            "product_key": [None],
            "month_start": pd.to_datetime(["2020-01-01"]),
            "monthly_units_sold": [10],
        }
    )

    with pytest.raises(ValueError, match="product_key"):
        engineer.transform(data)
