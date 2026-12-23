"""Build a customer dimension from Silver-layer data."""

import pandas as pd


class CustomerDimensionBuilder:
    """Create a customer dimension from Silver-layer data."""

    REQUIRED_COLUMNS = {"customer_id"}

    OUTPUT_COLUMNS = [
        "customer_key",
        "customer_id",
    ]

    UNKNOWN_KEY = 0

    def build(self, dataframe: pd.DataFrame) -> pd.DataFrame:
        """Build a dimension containing unique customer identifiers."""

        missing_columns = self.REQUIRED_COLUMNS - set(dataframe.columns)

        if missing_columns:
            raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

        customers = dataframe[["customer_id"]].copy()

        # Exclude missing IDs from the identified-customer records.
        customers = customers.dropna(subset=["customer_id"])

        # Keep one record per identified customer.
        customers = (
            customers.drop_duplicates(subset=["customer_id"])
            .sort_values(
                by="customer_id",
                kind="stable",
            )
            .reset_index(drop=True)
        )

        # Assign surrogate keys to identified customers.
        customers.insert(
            0,
            "customer_key",
            range(1, len(customers) + 1),
        )

        # Add an explicit Unknown customer member.
        unknown_customer = pd.DataFrame(
            {
                "customer_key": [self.UNKNOWN_KEY],
                "customer_id": pd.Series([pd.NA], dtype="Int64"),
            }
        )

        customers["customer_id"] = customers["customer_id"].astype("Int64")

        customers = pd.concat(
            [unknown_customer, customers],
            ignore_index=True,
        )

        return customers[self.OUTPUT_COLUMNS]
