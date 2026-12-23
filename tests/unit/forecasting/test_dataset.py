"""Unit tests for forecasting dataset preparation."""

import pandas as pd
import pytest

from enterprise_batch_processing.forecasting.dataset import (
    FEATURE_COLUMNS,
    ForecastingDatasetPreparer,
)


@pytest.fixture
def sample_splits() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Create sample chronological forecasting splits."""

    train = pd.DataFrame(
        {
            "product_key": ["A", "A", "B"],
            "month_start": pd.to_datetime(["2011-01-01", "2011-02-01", "2011-01-01"]),
            "monthly_units_sold": [100, 120, 80],
            "lag_1": [None, 100, None],
            "lag_2": [None, 90, None],
            "lag_3": [None, 85, None],
            "lag_6": [None, 80, None],
            "lag_12": [None, 75, None],
            "rolling_mean_3": [None, 95, None],
            "rolling_mean_6": [None, 90, None],
            "rolling_std_3": [None, 10, None],
            "year": [2011, 2011, 2011],
            "month": [1, 2, 1],
        }
    )

    validation = pd.DataFrame(
        {
            "product_key": ["A", "B"],
            "month_start": pd.to_datetime(["2011-07-01", "2011-07-01"]),
            "monthly_units_sold": [130, 90],
            "lag_1": [120, 80],
            "lag_2": [110, 75],
            "lag_3": [100, 70],
            "lag_6": [95, 65],
            "lag_12": [85, 60],
            "rolling_mean_3": [110, 75],
            "rolling_mean_6": [105, 70],
            "rolling_std_3": [10, 8],
            "year": [2011, 2011],
            "month": [7, 7],
        }
    )

    test = validation.copy()
    test["month_start"] = pd.to_datetime(["2011-09-01", "2011-09-01"])

    return train, validation, test


def test_prepare_removes_incomplete_training_rows(
    sample_splits: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
) -> None:
    """Only complete historical feature rows should remain in training."""

    train, validation, test = sample_splits

    result = ForecastingDatasetPreparer().prepare(
        train,
        validation,
        test,
    )

    assert len(result.X_train) == 1
    assert len(result.y_train) == 1
    assert result.y_train.iloc[0] == 120


def test_validation_and_test_rows_are_preserved(
    sample_splits: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
) -> None:
    """All complete validation and test rows should be preserved."""

    train, validation, test = sample_splits

    result = ForecastingDatasetPreparer().prepare(
        train,
        validation,
        test,
    )

    assert len(result.X_validation) == len(validation)
    assert len(result.X_test) == len(test)


def test_features_exclude_target_and_identifiers(
    sample_splits: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
) -> None:
    """Model features should exclude target and identifier columns."""

    train, validation, test = sample_splits

    result = ForecastingDatasetPreparer().prepare(
        train,
        validation,
        test,
    )

    assert list(result.X_train.columns) == FEATURE_COLUMNS
    assert "monthly_units_sold" not in result.X_train.columns
    assert "product_key" not in result.X_train.columns
    assert "month_start" not in result.X_train.columns


def test_identifiers_are_preserved_separately(
    sample_splits: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
) -> None:
    """Product and month identifiers should remain available."""

    train, validation, test = sample_splits

    result = ForecastingDatasetPreparer().prepare(
        train,
        validation,
        test,
    )

    assert list(result.train_identifiers.columns) == [
        "product_key",
        "month_start",
    ]

    assert len(result.train_identifiers) == len(result.X_train)


def test_prepared_features_have_no_missing_values(
    sample_splits: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
) -> None:
    """Prepared model features should contain no missing values."""

    train, validation, test = sample_splits

    result = ForecastingDatasetPreparer().prepare(
        train,
        validation,
        test,
    )

    assert not result.X_train.isna().any().any()
    assert not result.X_validation.isna().any().any()
    assert not result.X_test.isna().any().any()


def test_missing_required_column_is_rejected(
    sample_splits: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
) -> None:
    """Missing required columns should raise an error."""

    train, validation, test = sample_splits
    train = train.drop(columns=["lag_1"])

    with pytest.raises(ValueError, match="Missing columns"):
        ForecastingDatasetPreparer().prepare(
            train,
            validation,
            test,
        )


def test_missing_validation_features_are_rejected(
    sample_splits: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
) -> None:
    """Validation data must have complete features."""

    train, validation, test = sample_splits
    validation.loc[0, "lag_1"] = None

    with pytest.raises(ValueError, match="Features contain missing values"):
        ForecastingDatasetPreparer().prepare(
            train,
            validation,
            test,
        )


def test_missing_target_is_rejected(
    sample_splits: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
) -> None:
    """Missing target values should raise an error."""

    train, validation, test = sample_splits
    train.loc[1, "monthly_units_sold"] = None

    with pytest.raises(ValueError, match="Target contains missing values"):
        ForecastingDatasetPreparer().prepare(
            train,
            validation,
            test,
        )


def test_negative_target_is_rejected(
    sample_splits: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
) -> None:
    """Negative demand values should raise an error."""

    train, validation, test = sample_splits
    train.loc[1, "monthly_units_sold"] = -10

    with pytest.raises(ValueError, match="negative demand"):
        ForecastingDatasetPreparer().prepare(
            train,
            validation,
            test,
        )


def test_duplicate_product_month_is_rejected(
    sample_splits: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
) -> None:
    """Duplicate product-month records should raise an error."""

    train, validation, test = sample_splits
    train = pd.concat([train, train.iloc[[0]]], ignore_index=True)

    with pytest.raises(ValueError, match="Duplicate product-month"):
        ForecastingDatasetPreparer().prepare(
            train,
            validation,
            test,
        )


def test_empty_dataset_is_rejected(
    sample_splits: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
) -> None:
    """An empty split should raise an error."""

    train, validation, test = sample_splits
    empty_train = train.iloc[0:0].copy()

    with pytest.raises(ValueError, match="Dataset cannot be empty"):
        ForecastingDatasetPreparer().prepare(
            empty_train,
            validation,
            test,
        )
