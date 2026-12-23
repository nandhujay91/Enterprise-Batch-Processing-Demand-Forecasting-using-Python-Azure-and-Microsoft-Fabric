"""Split forecasting data into chronological training, validation and test sets."""

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class ForecastingDataSplit:
    """Hold the three chronological forecasting datasets."""

    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame


class ForecastingDataSplitter:
    """Split monthly forecasting data using fixed date boundaries."""

    def __init__(
        self,
        training_end: str = "2011-07-01",
        validation_end: str = "2011-09-01",
        test_end: str = "2011-12-01",
    ) -> None:
        """Initialize chronological split boundaries."""

        self.training_end = pd.Timestamp(training_end)
        self.validation_end = pd.Timestamp(validation_end)
        self.test_end = pd.Timestamp(test_end)

        if not (self.training_end < self.validation_end < self.test_end):
            raise ValueError(
                "Split boundaries must satisfy "
                "training_end < validation_end < test_end."
            )

    def split(self, data: pd.DataFrame) -> ForecastingDataSplit:
        """Create chronological training, validation and test datasets."""

        if data.empty:
            raise ValueError("Forecasting input cannot be empty.")

        if "month_start" not in data.columns:
            raise ValueError("Input must contain month_start.")

        dataset = data.copy()
        dataset["month_start"] = pd.to_datetime(dataset["month_start"])

        if dataset["month_start"].isna().any():
            raise ValueError("month_start contains missing values.")

        if dataset.duplicated(subset=["product_key", "month_start"]).any():
            raise ValueError("Duplicate product-month records detected.")

        if dataset["month_start"].max() >= self.test_end:
            raise ValueError("Input contains records beyond the test period.")

        train = dataset.loc[dataset["month_start"] < self.training_end].copy()

        validation = dataset.loc[
            (dataset["month_start"] >= self.training_end)
            & (dataset["month_start"] < self.validation_end)
        ].copy()

        test = dataset.loc[
            (dataset["month_start"] >= self.validation_end)
            & (dataset["month_start"] < self.test_end)
        ].copy()

        if train.empty or validation.empty or test.empty:
            raise ValueError(
                "Training, validation and test datasets must all contain records."
            )

        return ForecastingDataSplit(
            train=train.reset_index(drop=True),
            validation=validation.reset_index(drop=True),
            test=test.reset_index(drop=True),
        )
