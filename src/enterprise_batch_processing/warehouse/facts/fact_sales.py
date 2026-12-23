"""Build the sales fact table for the Gold warehouse layer."""

import pandas as pd


class FactSalesBuilder:
    """Build a transaction-level sales fact table."""

    REQUIRED_TRANSACTION_COLUMNS = {
        "invoice",
        "stock_code",
        "quantity",
        "invoice_date",
        "price",
        "customer_id",
        "country",
    }

    OUTPUT_COLUMNS = [
        "sales_key",
        "invoice",
        "product_key",
        "customer_key",
        "date_key",
        "country_key",
        "quantity",
        "unit_price",
        "gross_transaction_value",
        "transaction_type",
    ]

    UNKNOWN_KEY = 0

    def build(
        self,
        transactions: pd.DataFrame,
        product_dimension: pd.DataFrame,
        customer_dimension: pd.DataFrame,
        date_dimension: pd.DataFrame,
        country_dimension: pd.DataFrame,
    ) -> pd.DataFrame:
        """Build the fact table by mapping transactions to dimensions."""

        # Validate transaction columns.
        missing_columns = self.REQUIRED_TRANSACTION_COLUMNS - set(transactions.columns)

        if missing_columns:
            raise ValueError(f"Missing transaction columns: {sorted(missing_columns)}")

        # Validate dimension schemas.
        required_dimensions = {
            "product": (product_dimension, {"stock_code", "product_key"}),
            "customer": (customer_dimension, {"customer_id", "customer_key"}),
            "date": (date_dimension, {"full_date", "date_key"}),
            "country": (country_dimension, {"country_name", "country_key"}),
        }

        for dimension_name, (dimension, required) in required_dimensions.items():
            missing = required - set(dimension.columns)

            if missing:
                raise ValueError(
                    f"Missing columns in {dimension_name} dimension: {sorted(missing)}"
                )

        # Preserve source transaction order.
        fact = transactions.copy().reset_index(drop=True)

        # Create a unique transaction-line key.
        fact.insert(0, "sales_key", range(1, len(fact) + 1))

        # Standardize lookup values.
        fact["stock_code"] = fact["stock_code"].astype("string").str.strip()
        fact["country"] = fact["country"].astype("string").str.strip()
        fact["invoice"] = fact["invoice"].astype("string").str.strip()

        fact["invoice_date"] = pd.to_datetime(
            fact["invoice_date"],
            errors="raise",
        ).dt.normalize()

        # Map product keys.
        product_lookup = product_dimension[["stock_code", "product_key"]].copy()

        product_lookup["stock_code"] = (
            product_lookup["stock_code"].astype("string").str.strip()
        )

        fact = fact.merge(
            product_lookup,
            on="stock_code",
            how="left",
            validate="many_to_one",
            sort=False,
        )

        # Map customer keys.
        fact = fact.merge(
            customer_dimension[["customer_id", "customer_key"]],
            on="customer_id",
            how="left",
            validate="many_to_one",
            sort=False,
        )

        # Map date keys.
        date_lookup = date_dimension[["full_date", "date_key"]].copy()

        date_lookup["full_date"] = pd.to_datetime(
            date_lookup["full_date"],
            errors="raise",
        ).dt.normalize()

        fact = fact.merge(
            date_lookup,
            left_on="invoice_date",
            right_on="full_date",
            how="left",
            validate="many_to_one",
            sort=False,
        )

        # Map country keys.
        country_lookup = country_dimension[["country_name", "country_key"]].copy()

        country_lookup["country_name"] = (
            country_lookup["country_name"].astype("string").str.strip()
        )

        fact = fact.merge(
            country_lookup,
            left_on="country",
            right_on="country_name",
            how="left",
            validate="many_to_one",
            sort=False,
        )

        # Replace missing dimension keys with the Unknown key.
        key_columns = [
            "product_key",
            "customer_key",
            "date_key",
            "country_key",
        ]

        for column in key_columns:
            fact[column] = fact[column].fillna(self.UNKNOWN_KEY).astype("int64")

        # Preserve unit price and calculate transaction value.
        fact["unit_price"] = fact["price"].astype("float64")

        fact["gross_transaction_value"] = (
            fact["quantity"].astype("float64") * fact["unit_price"]
        )

        # Classify transaction records.
        cancellation_mask = fact["invoice"].str.startswith(
            "C",
            na=False,
        )

        adjustment_mask = ~cancellation_mask & (
            (fact["quantity"] < 0)
            | (fact["unit_price"] < 0)
            | (fact["unit_price"] == 0)
        )

        fact["transaction_type"] = "SALE"
        fact.loc[cancellation_mask, "transaction_type"] = "CANCELLATION"
        fact.loc[adjustment_mask, "transaction_type"] = "ADJUSTMENT"

        # Verify that no transaction rows were lost or duplicated.
        if len(fact) != len(transactions):
            raise ValueError(
                "Fact table row count does not match transaction row count."
            )

        return fact[self.OUTPUT_COLUMNS]
