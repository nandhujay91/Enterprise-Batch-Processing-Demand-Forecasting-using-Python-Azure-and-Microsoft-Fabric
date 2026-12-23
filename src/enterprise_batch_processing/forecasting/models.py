"""Machine-learning models for monthly demand forecasting."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor  # type: ignore[import-untyped]


class RandomForestDemandForecaster:
    """Random Forest model for global monthly demand forecasting."""

    def __init__(
        self,
        n_estimators: int = 200,
        max_depth: int | None = 12,
        min_samples_leaf: int = 2,
        random_state: int = 42,
        n_jobs: int = -1,
    ) -> None:
        """Initialize the Random Forest forecasting model."""

        if n_estimators <= 0:
            raise ValueError("n_estimators must be positive.")

        if max_depth is not None and max_depth <= 0:
            raise ValueError("max_depth must be positive or None.")

        if min_samples_leaf <= 0:
            raise ValueError("min_samples_leaf must be positive.")

        self.model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            random_state=random_state,
            n_jobs=n_jobs,
        )

        self._feature_columns: list[str] | None = None

    def fit(
        self,
        features: pd.DataFrame,
        target: pd.Series,
    ) -> RandomForestDemandForecaster:
        """Train the model using historical demand features."""

        self._validate_features(features)
        self._validate_target(target, len(features))

        self._feature_columns = features.columns.tolist()

        self.model.fit(features, target)

        return self

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        """Generate non-negative demand predictions."""

        if self._feature_columns is None:
            raise RuntimeError("Model must be fitted before prediction.")

        self._validate_features(features)

        if features.columns.tolist() != self._feature_columns:
            raise ValueError(
                "Prediction features must match the training feature columns "
                "and their order."
            )

        predictions = np.asarray(
            self.model.predict(features),
            dtype=float,
        )

        result: np.ndarray = np.maximum(predictions, 0.0)
        return result

    @staticmethod
    def _validate_features(features: pd.DataFrame) -> None:
        """Validate model input features."""

        if not isinstance(features, pd.DataFrame):
            raise TypeError("Features must be provided as a pandas DataFrame.")

        if features.empty:
            raise ValueError("Feature data cannot be empty.")

        if features.columns.empty:
            raise ValueError("At least one feature column is required.")

        if features.columns.duplicated().any():
            raise ValueError("Feature columns must be unique.")

        if not all(pd.api.types.is_numeric_dtype(dtype) for dtype in features.dtypes):
            raise ValueError("All model features must be numeric.")

        values = features.to_numpy(dtype=float)

        if not np.isfinite(values).all():
            raise ValueError("Features contain missing or non-finite values.")

    @staticmethod
    def _validate_target(target: pd.Series, expected_length: int) -> None:
        """Validate the demand target."""

        if not isinstance(target, pd.Series):
            raise TypeError("Target must be provided as a pandas Series.")

        if target.empty:
            raise ValueError("Target data cannot be empty.")

        if len(target) != expected_length:
            raise ValueError("Features and target must have equal row counts.")

        if not pd.api.types.is_numeric_dtype(target.dtype):
            raise ValueError("Target must contain numeric values.")

        values = target.to_numpy(dtype=float)

        if not np.isfinite(values).all():
            raise ValueError("Target contains missing or non-finite values.")

        if (values < 0).any():
            raise ValueError("Demand target cannot contain negative values.")
