"""Unit tests for machine-learning forecasting models."""

import numpy as np
import pandas as pd
import pytest

from enterprise_batch_processing.forecasting.models import (
    RandomForestDemandForecaster,
)


@pytest.fixture
def training_data() -> tuple[pd.DataFrame, pd.Series]:
    """Create sample historical demand features."""

    features = pd.DataFrame(
        {
            "lag_1": [10, 20, 30, 40, 50, 60],
            "lag_2": [8, 18, 28, 38, 48, 58],
            "rolling_mean_3": [9, 19, 29, 39, 49, 59],
        }
    )

    target = pd.Series([12, 22, 32, 42, 52, 62])

    return features, target


def test_model_can_be_fitted(
    training_data: tuple[pd.DataFrame, pd.Series],
) -> None:
    features, target = training_data

    model = RandomForestDemandForecaster(n_estimators=10)

    result = model.fit(features, target)

    assert result is model


def test_model_returns_predictions(
    training_data: tuple[pd.DataFrame, pd.Series],
) -> None:
    features, target = training_data

    model = RandomForestDemandForecaster(n_estimators=10)
    model.fit(features, target)

    predictions = model.predict(features)

    assert len(predictions) == len(features)
    assert np.isfinite(predictions).all()
    assert (predictions >= 0).all()


def test_prediction_before_training_raises_error(
    training_data: tuple[pd.DataFrame, pd.Series],
) -> None:
    features, _ = training_data

    model = RandomForestDemandForecaster(n_estimators=10)

    with pytest.raises(RuntimeError, match="must be fitted"):
        model.predict(features)


def test_empty_features_are_rejected() -> None:
    model = RandomForestDemandForecaster()

    with pytest.raises(ValueError, match="cannot be empty"):
        model.fit(pd.DataFrame(), pd.Series(dtype=float))


def test_missing_feature_values_are_rejected(
    training_data: tuple[pd.DataFrame, pd.Series],
) -> None:
    features, target = training_data
    features.loc[0, "lag_1"] = np.nan

    model = RandomForestDemandForecaster()

    with pytest.raises(ValueError, match="non-finite"):
        model.fit(features, target)


def test_infinite_feature_values_are_rejected(
    training_data: tuple[pd.DataFrame, pd.Series],
) -> None:
    features, target = training_data
    features["lag_1"] = features["lag_1"].astype(float)
    features.loc[0, "lag_1"] = np.inf

    model = RandomForestDemandForecaster()

    with pytest.raises(ValueError, match="non-finite"):
        model.fit(features, target)


def test_negative_target_is_rejected(
    training_data: tuple[pd.DataFrame, pd.Series],
) -> None:
    features, target = training_data
    target.iloc[0] = -10

    model = RandomForestDemandForecaster()

    with pytest.raises(ValueError, match="negative"):
        model.fit(features, target)


def test_mismatched_target_length_is_rejected(
    training_data: tuple[pd.DataFrame, pd.Series],
) -> None:
    features, target = training_data

    model = RandomForestDemandForecaster()

    with pytest.raises(ValueError, match="equal row counts"):
        model.fit(features, target.iloc[:-1])


def test_changed_feature_columns_are_rejected(
    training_data: tuple[pd.DataFrame, pd.Series],
) -> None:
    features, target = training_data

    model = RandomForestDemandForecaster(n_estimators=10)
    model.fit(features, target)

    changed_features = features[["lag_2", "lag_1", "rolling_mean_3"]]

    with pytest.raises(ValueError, match="feature columns"):
        model.predict(changed_features)


def test_invalid_model_parameters_are_rejected() -> None:
    with pytest.raises(ValueError, match="n_estimators"):
        RandomForestDemandForecaster(n_estimators=0)

    with pytest.raises(ValueError, match="max_depth"):
        RandomForestDemandForecaster(max_depth=0)

    with pytest.raises(ValueError, match="min_samples_leaf"):
        RandomForestDemandForecaster(min_samples_leaf=0)
