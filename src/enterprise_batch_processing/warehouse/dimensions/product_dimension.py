"""Build the product dimension for the Gold warehouse layer."""

import pandas as pd


class ProductDimensionBuilder:
    """Create a clean product dimension from Silver-layer data."""

    REQUIRED_COLUMNS = {"stock_code", "description"}

    OUTPUT_COLUMNS = [
        "product_key",
        "stock_code",
        "description",
    ]

    def build(self, dataframe: pd.DataFrame) -> pd.DataFrame:
        """Build a product dimension with unique product identifiers."""

        missing_columns = self.REQUIRED_COLUMNS - set(dataframe.columns)

        if missing_columns:
            raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

        products = dataframe[["stock_code", "description"]].copy()

        # Standardize product identifiers and descriptions.
        products["stock_code"] = products["stock_code"].astype("string").str.strip()

        products["description"] = products["description"].astype("string").str.strip()

        # Exclude records without a usable product identifier.
        products = products.dropna(subset=["stock_code"])
        products = products[products["stock_code"] != ""]

        # Prefer a non-empty description for each product.
        products["description"] = products["description"].replace("", pd.NA)

        products = (
            products.sort_values(
                by=["stock_code", "description"],
                na_position="last",
                kind="stable",
            )
            .drop_duplicates(
                subset=["stock_code"],
                keep="first",
            )
            .reset_index(drop=True)
        )

        # Assign surrogate keys for this dimension build.
        products.insert(
            0,
            "product_key",
            range(1, len(products) + 1),
        )

        return products[self.OUTPUT_COLUMNS]
