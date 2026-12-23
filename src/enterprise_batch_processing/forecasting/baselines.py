"""Baseline forecasting models for monthly product demand."""

from __future__ import annotations

import pandas as pd


class NaiveForecaster:
    """Forecast demand using the latest available observation."""

    def __init__(
        self,
        target_column: str = "monthly_units_sold",
    ) -> None:
        self.target_column = target_column
        self._last_values: pd.Series | None = None

    def fit(self, train: pd.DataFrame) -> NaiveForecaster:
        """Learn the latest demand value for each product."""
        self._validate_input(train)

        ordered = train.sort_values(["product_key", "month_start"])

        self._last_values = ordered.groupby("product_key")[self.target_column].last()

        return self

    def predict(self, future: pd.DataFrame) -> pd.DataFrame:
        """Generate forecasts for the requested product-month rows."""
        if self._last_values is None:
            raise RuntimeError("Forecaster must be fitted before prediction.")

        self._validate_input(future)

        result = future[["product_key", "month_start"]].copy()
        result["forecast"] = result["product_key"].map(self._last_values)

        if result["forecast"].isna().any():
            raise ValueError("Missing training history for one or more products.")

        return result

    def _validate_input(self, data: pd.DataFrame) -> None:
        """Validate the required forecasting columns."""
        required_columns = {
            "product_key",
            "month_start",
            self.target_column,
        }

        missing_columns = required_columns.difference(data.columns)

        if missing_columns:
            raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

        if data.empty:
            raise ValueError("Input data cannot be empty.")


class SeasonalNaiveForecaster:
    """Forecast demand using the same month from the previous year."""

    def __init__(
        self,
        target_column: str = "monthly_units_sold",
        seasonal_period: int = 12,
    ) -> None:
        if seasonal_period <= 0:
            raise ValueError("Seasonal period must be positive.")

        self.target_column = target_column
        self.seasonal_period = seasonal_period
        self._history: pd.DataFrame | None = None

    def fit(self, train: pd.DataFrame) -> SeasonalNaiveForecaster:
        """Store historical product-month demand."""
        self._validate_input(train)

        self._history = train[["product_key", "month_start", self.target_column]].copy()

        self._history["month_start"] = pd.to_datetime(self._history["month_start"])

        return self

    def predict(self, future: pd.DataFrame) -> pd.DataFrame:
        """Generate seasonal forecasts with a naïve fallback."""
        if self._history is None:
            raise RuntimeError("Forecaster must be fitted before prediction.")

        self._validate_input(future)

        result = future[["product_key", "month_start"]].copy()
        result["month_start"] = pd.to_datetime(result["month_start"])

        seasonal_history = self._history.rename(
            columns={
                "month_start": "source_month",
                self.target_column: "seasonal_forecast",
            }
        )

        seasonal_history["month_start"] = seasonal_history[
            "source_month"
        ] + pd.DateOffset(months=self.seasonal_period)

        result = result.merge(
            seasonal_history[["product_key", "month_start", "seasonal_forecast"]],
            on=["product_key", "month_start"],
            how="left",
            validate="many_to_one",
        )

        latest_history = (
            self._history.sort_values(["product_key", "month_start"])
            .groupby("product_key")[self.target_column]
            .last()
        )

        result["naive_fallback"] = result["product_key"].map(latest_history)

        result["forecast"] = result["seasonal_forecast"].fillna(
            result["naive_fallback"]
        )

        if result["forecast"].isna().any():
            raise ValueError("Missing training history for one or more products.")

        return result[["product_key", "month_start", "forecast"]]

    def _validate_input(self, data: pd.DataFrame) -> None:
        """Validate the required forecasting columns."""
        required_columns = {
            "product_key",
            "month_start",
            self.target_column,
        }

        missing_columns = required_columns.difference(data.columns)

        if missing_columns:
            raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

        if data.empty:
            raise ValueError("Input data cannot be empty.")


class CrostonSBAForecaster:
    """Forecast intermittent demand using Croston's SBA method."""

    def __init__(
        self,
        target_column: str = "monthly_units_sold",
        alpha: float = 0.1,
    ) -> None:
        if not 0 < alpha <= 1:
            raise ValueError("Alpha must be greater than 0 and at most 1.")

        self.target_column = target_column
        self.alpha = alpha
        self._forecasts: dict[int, float] | None = None

    def fit(self, train: pd.DataFrame) -> CrostonSBAForecaster:
        """Estimate product-level demand size and demand intervals."""
        required_columns = {
            "product_key",
            "month_start",
            self.target_column,
        }

        missing_columns = required_columns.difference(train.columns)

        if missing_columns:
            raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

        if train.empty:
            raise ValueError("Training data cannot be empty.")

        if train[self.target_column].isna().any():
            raise ValueError("Demand values cannot contain missing values.")

        if not pd.api.types.is_numeric_dtype(train[self.target_column]):
            raise ValueError("Demand values must be numeric.")

        if (
            not train[self.target_column]
            .map(lambda value: pd.notna(value) and float("-inf") < value < float("inf"))
            .all()
        ):
            raise ValueError("Demand values must be finite.")

        if (train[self.target_column] < 0).any():
            raise ValueError("Demand values cannot be negative.")

        if train["product_key"].isna().any():
            raise ValueError("Product keys cannot contain missing values.")

        if train["month_start"].isna().any():
            raise ValueError("Month values cannot contain missing values.")

        if train.duplicated(["product_key", "month_start"]).any():
            raise ValueError("Duplicate product-month observations found.")

        ordered = train.sort_values(["product_key", "month_start"])

        self._forecasts = {}

        for product_key, group in ordered.groupby("product_key"):
            product_id = int(str(product_key))

            demand = group[self.target_column].to_numpy(dtype=float)

            non_zero_positions = [
                index for index, value in enumerate(demand) if value > 0
            ]

            if not non_zero_positions:
                self._forecasts[product_id] = 0.0
                continue

            first_position = non_zero_positions[0]
            first_demand = demand[first_position]

            # Initialise demand size and interval.
            z = first_demand
            p = float(first_position + 1)

            previous_position = first_position

            # Apply exponential smoothing to subsequent demand events.
            for position in non_zero_positions[1:]:
                interval = float(position - previous_position)

                z = self.alpha * demand[position] + (1 - self.alpha) * z

                p = self.alpha * interval + (1 - self.alpha) * p

                previous_position = position

            # Apply Syntetos-Boylan bias correction.
            forecast = (1 - self.alpha / 2) * z / p

            self._forecasts[product_id] = float(forecast)

        return self

    def predict(self, future: pd.DataFrame) -> pd.DataFrame:
        """Generate constant product-level SBA forecasts."""
        if self._forecasts is None:
            raise RuntimeError("Forecaster must be fitted before prediction.")

        required_columns = {"product_key", "month_start"}
        missing_columns = required_columns.difference(future.columns)

        if missing_columns:
            raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

        if future.empty:
            raise ValueError("Prediction data cannot be empty.")

        if future["product_key"].isna().any():
            raise ValueError("Product keys cannot contain missing values.")

        if future["month_start"].isna().any():
            raise ValueError("Month values cannot contain missing values.")

        result = future[["product_key", "month_start"]].copy()

        result["forecast"] = result["product_key"].map(self._forecasts)

        if result["forecast"].isna().any():
            raise ValueError("Missing training history for one or more products.")

        return result
