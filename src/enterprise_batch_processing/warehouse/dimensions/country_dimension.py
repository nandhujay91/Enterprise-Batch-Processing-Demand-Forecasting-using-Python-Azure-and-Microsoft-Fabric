"""Build the country dimension for the Gold warehouse layer."""

import pandas as pd


class CountryDimensionBuilder:
    """Create a country dimension from Silver-layer data."""

    REQUIRED_COLUMNS = {"country"}

    OUTPUT_COLUMNS = [
        "country_key",
        "country_name",
    ]

    def build(self, dataframe: pd.DataFrame) -> pd.DataFrame:
        """Build a dimension containing unique country names."""

        missing_columns = self.REQUIRED_COLUMNS - set(dataframe.columns)

        if missing_columns:
            raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

        countries = dataframe[["country"]].copy()

        countries["country"] = countries["country"].astype("string").str.strip()

        countries = countries.dropna(subset=["country"])
        countries = countries[countries["country"] != ""]

        countries = (
            countries.drop_duplicates(subset=["country"])
            .sort_values(by="country", kind="stable")
            .reset_index(drop=True)
            .rename(columns={"country": "country_name"})
        )

        countries.insert(
            0,
            "country_key",
            range(1, len(countries) + 1),
        )

        return countries[self.OUTPUT_COLUMNS]
