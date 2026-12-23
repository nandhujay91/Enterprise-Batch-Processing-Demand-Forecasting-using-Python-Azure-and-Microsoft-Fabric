import pandas as pd
import pytest

from enterprise_batch_processing.features.forecasting_split import (
    ForecastingDataSplitter,
)


@pytest.fixture
def forecasting_data() -> pd.DataFrame:
    """Create sample monthly forecasting data."""

    return pd.DataFrame(
        {
            "product_key": [1, 1, 1, 1, 1, 1],
            "month_start": [
                "2011-05-01",
                "2011-06-01",
                "2011-07-01",
                "2011-08-01",
                "2011-09-01",
                "2011-10-01",
            ],
            "monthly_units_sold": [10, 12, 15, 14, 18, 20],
        }
    )


def test_split_creates_correct_chronological_periods(
    forecasting_data: pd.DataFrame,
) -> None:
    splitter = ForecastingDataSplitter()
    result = splitter.split(forecasting_data)

    assert len(result.train) == 2
    assert len(result.validation) == 2
    assert len(result.test) == 2


def test_split_uses_correct_date_boundaries(
    forecasting_data: pd.DataFrame,
) -> None:
    result = ForecastingDataSplitter().split(forecasting_data)

    assert result.train["month_start"].max() < pd.Timestamp("2011-07-01")
    assert result.validation["month_start"].min() == pd.Timestamp("2011-07-01")
    assert result.validation["month_start"].max() == pd.Timestamp("2011-08-01")
    assert result.test["month_start"].min() == pd.Timestamp("2011-09-01")


def test_split_does_not_overlap_periods(
    forecasting_data: pd.DataFrame,
) -> None:
    result = ForecastingDataSplitter().split(forecasting_data)

    train_dates = set(result.train["month_start"])
    validation_dates = set(result.validation["month_start"])
    test_dates = set(result.test["month_start"])

    assert train_dates.isdisjoint(validation_dates)
    assert train_dates.isdisjoint(test_dates)
    assert validation_dates.isdisjoint(test_dates)


def test_split_rejects_empty_input() -> None:
    splitter = ForecastingDataSplitter()

    with pytest.raises(ValueError, match="cannot be empty"):
        splitter.split(pd.DataFrame())


def test_split_rejects_missing_month_column() -> None:
    splitter = ForecastingDataSplitter()

    data = pd.DataFrame({"product_key": [1]})

    with pytest.raises(ValueError, match="month_start"):
        splitter.split(data)


def test_split_rejects_duplicate_product_months(
    forecasting_data: pd.DataFrame,
) -> None:
    duplicate_data = pd.concat(
        [forecasting_data, forecasting_data.iloc[[0]]],
        ignore_index=True,
    )

    with pytest.raises(ValueError, match="Duplicate"):
        ForecastingDataSplitter().split(duplicate_data)


def test_split_rejects_invalid_date_boundaries() -> None:
    with pytest.raises(ValueError, match="boundaries"):
        ForecastingDataSplitter(
            training_end="2011-09-01",
            validation_end="2011-07-01",
            test_end="2011-12-01",
        )


def test_split_rejects_data_beyond_test_period(
    forecasting_data: pd.DataFrame,
) -> None:
    forecasting_data.loc[0, "month_start"] = "2012-01-01"

    with pytest.raises(ValueError, match="beyond the test period"):
        ForecastingDataSplitter().split(forecasting_data)
