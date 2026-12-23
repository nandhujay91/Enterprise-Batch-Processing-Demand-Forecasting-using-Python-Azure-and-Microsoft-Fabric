"""Prepare leakage-safe datasets for demand forecasting models."""

from dataclasses import dataclass

import pandas as pd

FEATURE_COLUMNS = [
    "lag_1",
    "lag_2",
    "lag_3",
    "lag_6",
    "lag_12",
    "rolling_mean_3",
    "rolling_mean_6",
    "rolling_std_3",
    "year",
    "month",
]

TARGET_COLUMN = "monthly_units_sold"

IDENTIFIER_COLUMNS = [
    "product_key",
    "month_start",
]


@dataclass(frozen=True)
class PreparedForecastingData:
    """Container for prepared model datasets and identifiers."""

    X_train: pd.DataFrame
    y_train: pd.Series
    train_identifiers: pd.DataFrame

    X_validation: pd.DataFrame
    y_validation: pd.Series
    validation_identifiers: pd.DataFrame

    X_test: pd.DataFrame
    y_test: pd.Series
    test_identifiers: pd.DataFrame


class ForecastingDatasetPreparer:
    """Prepare complete feature and target datasets for ML."""

    def prepare(
        self,
        train: pd.DataFrame,
        validation: pd.DataFrame,
        test: pd.DataFrame,
    ) -> PreparedForecastingData:
        """Validate and prepare train, validation and test datasets."""

        prepared_splits: dict[str, tuple[pd.DataFrame, pd.Series, pd.DataFrame]] = {}

        splits = {
            "train": train,
            "validation": validation,
            "test": test,
        }

        for split_name, data in splits.items():
            prepared_splits[split_name] = self._prepare_split(
                data=data,
                split_name=split_name,
                drop_incomplete=(split_name == "train"),
            )

        return PreparedForecastingData(
            X_train=prepared_splits["train"][0],
            y_train=prepared_splits["train"][1],
            train_identifiers=prepared_splits["train"][2],
            X_validation=prepared_splits["validation"][0],
            y_validation=prepared_splits["validation"][1],
            validation_identifiers=prepared_splits["validation"][2],
            X_test=prepared_splits["test"][0],
            y_test=prepared_splits["test"][1],
            test_identifiers=prepared_splits["test"][2],
        )

    def _prepare_split(
        self,
        data: pd.DataFrame,
        split_name: str,
        drop_incomplete: bool,
    ) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
        """Validate and separate one chronological data split."""

        required_columns = FEATURE_COLUMNS + [TARGET_COLUMN] + IDENTIFIER_COLUMNS

        missing_columns = set(required_columns).difference(data.columns)

        if missing_columns:
            raise ValueError(
                f"{split_name}: Missing columns: {sorted(missing_columns)}"
            )

        if data.empty:
            raise ValueError(f"{split_name}: Dataset cannot be empty.")

        result = data.copy()

        if result[IDENTIFIER_COLUMNS].isna().any().any():
            raise ValueError(
                f"{split_name}: Identifiers cannot contain missing values."
            )

        if result.duplicated(IDENTIFIER_COLUMNS).any():
            raise ValueError(f"{split_name}: Duplicate product-month records found.")

        if result[TARGET_COLUMN].isna().any():
            raise ValueError(f"{split_name}: Target contains missing values.")

        if (result[TARGET_COLUMN] < 0).any():
            raise ValueError(f"{split_name}: Target contains negative demand.")

        if drop_incomplete:
            result = result.dropna(subset=FEATURE_COLUMNS).copy()
        elif result[FEATURE_COLUMNS].isna().any().any():
            raise ValueError(f"{split_name}: Features contain missing values.")

        if result.empty:
            raise ValueError(f"{split_name}: No complete feature rows available.")

        features = result[FEATURE_COLUMNS].copy()
        target = result[TARGET_COLUMN].copy()
        identifiers = result[IDENTIFIER_COLUMNS].copy()

        if features.isna().any().any():
            raise ValueError(f"{split_name}: Prepared features contain missing values.")

        return features, target, identifiers
