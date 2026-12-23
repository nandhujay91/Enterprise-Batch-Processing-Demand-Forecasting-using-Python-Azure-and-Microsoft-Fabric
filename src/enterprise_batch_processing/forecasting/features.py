"""Feature engineering for monthly product demand forecasting."""

import pandas as pd

REQUIRED_COLUMNS = {
    "product_key",
    "month_start",
    "monthly_units_sold",
}

LAG_PERIODS = (1, 2, 3, 6, 12)
ROLLING_WINDOWS = (3, 6)


class DemandFeatureEngineer:
    """Generate leakage-safe historical demand features."""

    def transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Generate lag, rolling and calendar features."""

        missing_columns = REQUIRED_COLUMNS.difference(data.columns)

        if missing_columns:
            raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

        if data.empty:
            raise ValueError("Input dataset cannot be empty.")

        if data["product_key"].isna().any():
            raise ValueError("product_key cannot contain missing values.")

        if data["month_start"].isna().any():
            raise ValueError("month_start cannot contain missing values.")

        if data["monthly_units_sold"].isna().any():
            raise ValueError("monthly_units_sold cannot contain missing values.")

        if (data["monthly_units_sold"] < 0).any():
            raise ValueError("Demand cannot contain negative values.")

        duplicate_mask = data.duplicated(subset=["product_key", "month_start"])

        if duplicate_mask.any():
            raise ValueError("Duplicate product-month records are not allowed.")

        result = data.copy()

        result["month_start"] = pd.to_datetime(result["month_start"])

        result = result.sort_values(["product_key", "month_start"]).reset_index(
            drop=True
        )

        grouped_demand = result.groupby(
            "product_key",
            sort=False,
        )["monthly_units_sold"]

        # Historical demand lag features.
        for lag in LAG_PERIODS:
            result[f"lag_{lag}"] = grouped_demand.shift(lag)

        # Rolling features use only previous months.
        for window in ROLLING_WINDOWS:
            result[f"rolling_mean_{window}"] = result.groupby(
                "product_key", sort=False
            )["monthly_units_sold"].transform(
                lambda series, window=window: (
                    series.shift(1).rolling(window=window, min_periods=window).mean()
                )
            )

        result["rolling_std_3"] = result.groupby("product_key", sort=False)[
            "monthly_units_sold"
        ].transform(
            lambda series: series.shift(1).rolling(window=3, min_periods=3).std()
        )

        # Calendar features.
        result["year"] = result["month_start"].dt.year
        result["month"] = result["month_start"].dt.month

        return result
