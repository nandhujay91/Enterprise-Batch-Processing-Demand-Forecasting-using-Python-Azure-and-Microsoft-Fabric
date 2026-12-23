"""Prepare a complete monthly dataset for demand forecasting."""

import pandas as pd


class ForecastingDatasetBuilder:
    """Apply training-based product eligibility and monthly calendar completion."""

    REQUIRED_COLUMNS = {
        "product_key",
        "stock_code",
        "description",
        "year",
        "month",
        "monthly_units_sold",
        "unique_invoices",
        "sales_transaction_lines",
        "month_start",
    }

    def __init__(
        self,
        minimum_observed_months: int = 12,
        training_cutoff: str = "2011-07-01",
        incomplete_month_cutoff: str = "2011-12-01",
    ) -> None:
        """Initialize forecasting dataset configuration."""

        if minimum_observed_months < 1:
            raise ValueError("minimum_observed_months must be at least 1.")

        self.minimum_observed_months = minimum_observed_months
        self.training_cutoff = pd.Timestamp(training_cutoff)
        self.incomplete_month_cutoff = pd.Timestamp(incomplete_month_cutoff)

        if self.training_cutoff >= self.incomplete_month_cutoff:
            raise ValueError(
                "training_cutoff must be earlier than incomplete_month_cutoff."
            )

    def build(self, monthly_demand: pd.DataFrame) -> pd.DataFrame:
        """Build a complete monthly dataset for eligible products."""

        self._validate_input(monthly_demand)

        data = monthly_demand.copy()
        data["month_start"] = pd.to_datetime(data["month_start"])

        # Exclude incomplete months.
        data = data.loc[data["month_start"] < self.incomplete_month_cutoff].copy()

        if data.empty:
            raise ValueError("No complete monthly demand records available.")

        # Determine product eligibility using training-period observations only.
        training_data = data.loc[data["month_start"] < self.training_cutoff].copy()

        if training_data.empty:
            raise ValueError("No training-period records available.")

        product_history = training_data.groupby("product_key")["month_start"].nunique()

        eligible_products = product_history[
            product_history >= self.minimum_observed_months
        ].index

        data = data.loc[data["product_key"].isin(eligible_products)].copy()

        if data.empty:
            raise ValueError("No products meet the training eligibility threshold.")

        # Use the final complete month as the common calendar end.
        dataset_end = pd.Timestamp(data["month_start"].max())

        # Each product starts from its first observed month.
        product_ranges = (
            data.groupby("product_key")["month_start"]
            .min()
            .rename("first_month")
            .reset_index()
        )

        calendar_frames: list[pd.DataFrame] = []

        for _, row in product_ranges.iterrows():
            first_month = pd.Timestamp(row["first_month"])

            if pd.isna(first_month):
                raise ValueError("Product calendar contains missing dates.")

            calendar = self._create_product_calendar(
                product_key=row["product_key"],
                first_month=first_month,
                last_month=dataset_end,
            )

            calendar_frames.append(calendar)

        product_calendar = pd.concat(
            calendar_frames,
            ignore_index=True,
        )

        # Attach product attributes.
        product_attributes = data[
            ["product_key", "stock_code", "description"]
        ].drop_duplicates(subset=["product_key"])

        product_calendar = product_calendar.merge(
            product_attributes,
            on="product_key",
            how="left",
            validate="many_to_one",
        )

        # Attach observed monthly demand.
        forecasting_data = product_calendar.merge(
            data[
                [
                    "product_key",
                    "month_start",
                    "monthly_units_sold",
                    "unique_invoices",
                    "sales_transaction_lines",
                ]
            ],
            on=["product_key", "month_start"],
            how="left",
            validate="one_to_one",
        )

        # Fill missing product-month observations with zero demand.
        measure_columns = [
            "monthly_units_sold",
            "unique_invoices",
            "sales_transaction_lines",
        ]

        forecasting_data[measure_columns] = forecasting_data[measure_columns].fillna(0)

        # Add calendar attributes.
        forecasting_data["year"] = forecasting_data["month_start"].dt.year
        forecasting_data["month"] = forecasting_data["month_start"].dt.month

        # Distinguish observed records from inserted zero-demand months.
        forecasting_data["is_observed"] = (
            forecasting_data["sales_transaction_lines"] > 0
        )

        forecasting_data = forecasting_data.sort_values(
            ["product_key", "month_start"]
        ).reset_index(drop=True)

        self._validate_output(forecasting_data)

        return forecasting_data

    @staticmethod
    def _create_product_calendar(
        product_key: object,
        first_month: pd.Timestamp,
        last_month: pd.Timestamp,
    ) -> pd.DataFrame:
        """Create a continuous monthly calendar for one product."""

        months = pd.date_range(
            start=first_month,
            end=last_month,
            freq="MS",
        )

        return pd.DataFrame(
            {
                "product_key": [product_key] * len(months),
                "month_start": months,
            }
        )

    def _validate_input(self, data: pd.DataFrame) -> None:
        """Validate monthly demand input."""

        missing_columns = self.REQUIRED_COLUMNS.difference(data.columns)

        if missing_columns:
            raise ValueError(
                f"Input is missing required columns: {sorted(missing_columns)}"
            )

        if data.empty:
            raise ValueError("Monthly demand input cannot be empty.")

        if data["month_start"].isna().any():
            raise ValueError("month_start contains missing values.")

        if data["product_key"].isna().any():
            raise ValueError("product_key contains missing values.")

        if data.duplicated(subset=["product_key", "month_start"]).any():
            raise ValueError("Duplicate product-month records detected.")

    def _validate_output(self, data: pd.DataFrame) -> None:
        """Validate forecasting dataset output."""

        if data.empty:
            raise ValueError("Forecasting dataset is empty.")

        if data.isnull().any().any():
            raise ValueError("Forecasting dataset contains missing values.")

        if data.duplicated(subset=["product_key", "month_start"]).any():
            raise ValueError("Duplicate product-month records detected.")

        if data["monthly_units_sold"].lt(0).any():
            raise ValueError("Negative monthly demand values detected.")

        if data["month_start"].max() >= self.incomplete_month_cutoff:
            raise ValueError("Incomplete month found in output.")

        # Every eligible product must extend to the dataset's final month.
        dataset_end = data["month_start"].max()

        for _, product_data in data.groupby("product_key"):
            months = product_data["month_start"].sort_values()

            expected_months = pd.date_range(
                start=months.iloc[0],
                end=dataset_end,
                freq="MS",
            )

            if not months.reset_index(drop=True).equals(pd.Series(expected_months)):
                raise ValueError(
                    "Product calendar is not continuous through dataset end."
                )
