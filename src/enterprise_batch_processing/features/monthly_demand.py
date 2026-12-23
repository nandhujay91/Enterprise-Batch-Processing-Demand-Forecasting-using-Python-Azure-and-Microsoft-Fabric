"""Build monthly product-level demand features."""

import pandas as pd


class MonthlyDemandBuilder:
    """Aggregate sales transactions into monthly product demand."""

    REQUIRED_FACT_COLUMNS = {
        "product_key",
        "date_key",
        "invoice",
        "quantity",
        "transaction_type",
    }

    REQUIRED_PRODUCT_COLUMNS = {
        "product_key",
        "stock_code",
        "description",
    }

    REQUIRED_DATE_COLUMNS = {
        "date_key",
        "year",
        "month",
    }

    def build(
        self,
        fact_sales: pd.DataFrame,
        dim_product: pd.DataFrame,
        dim_date: pd.DataFrame,
    ) -> pd.DataFrame:
        """Create monthly demand records for each product."""

        self._validate_inputs(fact_sales, dim_product, dim_date)

        sales = fact_sales.loc[fact_sales["transaction_type"].eq("SALE")].copy()

        if sales.empty:
            raise ValueError("No SALE transactions available for demand aggregation.")

        # Join product attributes.
        sales = sales.merge(
            dim_product[["product_key", "stock_code", "description"]],
            on="product_key",
            how="left",
            validate="many_to_one",
        )

        # Join calendar attributes.
        sales = sales.merge(
            dim_date[["date_key", "year", "month"]],
            on="date_key",
            how="left",
            validate="many_to_one",
        )

        if sales[["stock_code", "year", "month"]].isna().any().any():
            raise ValueError("Missing product or date dimension values after joining.")

        # Aggregate at product-month grain.
        monthly_demand = sales.groupby(
            ["product_key", "stock_code", "description", "year", "month"],
            as_index=False,
            observed=True,
        ).agg(
            monthly_units_sold=("quantity", "sum"),
            unique_invoices=("invoice", "nunique"),
            sales_transaction_lines=("invoice", "size"),
        )

        monthly_demand["month_start"] = pd.to_datetime(
            {
                "year": monthly_demand["year"],
                "month": monthly_demand["month"],
                "day": 1,
            }
        )

        monthly_demand = monthly_demand.sort_values(
            ["product_key", "month_start"]
        ).reset_index(drop=True)

        self._validate_output(monthly_demand)

        return monthly_demand

    def _validate_inputs(
        self,
        fact_sales: pd.DataFrame,
        dim_product: pd.DataFrame,
        dim_date: pd.DataFrame,
    ) -> None:
        """Validate required input columns and dimension keys."""

        inputs = {
            "fact_sales": (fact_sales, self.REQUIRED_FACT_COLUMNS),
            "dim_product": (dim_product, self.REQUIRED_PRODUCT_COLUMNS),
            "dim_date": (dim_date, self.REQUIRED_DATE_COLUMNS),
        }

        for name, (frame, required_columns) in inputs.items():
            missing = required_columns.difference(frame.columns)

            if missing:
                raise ValueError(
                    f"{name} is missing required columns: {sorted(missing)}"
                )

            if frame.empty:
                raise ValueError(f"{name} cannot be empty.")

        if dim_product["product_key"].duplicated().any():
            raise ValueError("Duplicate product_key values found in dim_product.")

        if dim_date["date_key"].duplicated().any():
            raise ValueError("Duplicate date_key values found in dim_date.")

    def _validate_output(self, monthly_demand: pd.DataFrame) -> None:
        """Validate the generated monthly demand dataset."""

        if monthly_demand.empty:
            raise ValueError("Monthly demand output is empty.")

        if monthly_demand.duplicated(subset=["product_key", "year", "month"]).any():
            raise ValueError("Duplicate product-month records detected.")

        if monthly_demand["monthly_units_sold"].le(0).any():
            raise ValueError("Monthly demand contains non-positive sales quantities.")
