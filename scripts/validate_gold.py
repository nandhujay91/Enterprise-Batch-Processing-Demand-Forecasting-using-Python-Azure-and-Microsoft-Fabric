"""Validate Gold warehouse tables and referential integrity."""

import logging
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
GOLD_DIR = PROJECT_ROOT / "data" / "gold"


def main() -> None:
    """Validate Gold warehouse tables."""

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    logger = logging.getLogger(__name__)

    # Load Gold tables.
    tables = {
        name: pd.read_parquet(GOLD_DIR / f"{name}.parquet")
        for name in [
            "dim_product",
            "dim_customer",
            "dim_date",
            "dim_country",
            "fact_sales",
        ]
    }

    product = tables["dim_product"]
    customer = tables["dim_customer"]
    date = tables["dim_date"]
    country = tables["dim_country"]
    fact = tables["fact_sales"]

    # Validate row counts and primary-key uniqueness.
    dimensions = {
        "dim_product": (product, "product_key"),
        "dim_customer": (customer, "customer_key"),
        "dim_date": (date, "date_key"),
        "dim_country": (country, "country_key"),
    }

    logger.info("DIMENSION PRIMARY-KEY VALIDATION")

    for name, (dimension, key) in dimensions.items():
        unique = dimension[key].is_unique
        null_keys = int(dimension[key].isna().sum())

        logger.info(
            "%s | rows=%s | unique_keys=%s | null_keys=%s",
            name,
            len(dimension),
            unique,
            null_keys,
        )

        assert unique, f"Duplicate keys found in {name}"
        assert null_keys == 0, f"Null keys found in {name}"

    # Validate the Unknown customer member.
    unknown_customer = customer.loc[customer["customer_key"] == 0]

    assert len(unknown_customer) == 1, (
        "Customer dimension must contain exactly one Unknown member."
    )

    logger.info("Unknown customer member: VALID")

    # Validate fact-table primary key.
    assert fact["sales_key"].is_unique, "Duplicate sales keys found."
    assert fact["sales_key"].notna().all(), "Null sales keys found."

    # Validate all foreign-key relationships.
    foreign_keys = {
        "product_key": product["product_key"],
        "customer_key": customer["customer_key"],
        "date_key": date["date_key"],
        "country_key": country["country_key"],
    }

    logger.info("FACT TABLE REFERENTIAL INTEGRITY")

    for fact_column, dimension_keys in foreign_keys.items():
        invalid = ~fact[fact_column].isin(dimension_keys)
        invalid_count = int(invalid.sum())

        logger.info(
            "%s | invalid references=%s",
            fact_column,
            invalid_count,
        )

        assert invalid_count == 0, f"Invalid foreign-key references in {fact_column}"

    # Validate transaction values.
    assert fact["gross_transaction_value"].notna().all(), (
        "Null transaction values found."
    )

    # Report transaction classification.
    logger.info("TRANSACTION TYPE DISTRIBUTION")
    logger.info(
        "\n%s",
        fact["transaction_type"].value_counts(dropna=False).to_string(),
    )

    # Final summary.
    logger.info("GOLD WAREHOUSE VALIDATION PASSED")
    logger.info("Total fact rows: %s", len(fact))
    logger.info(
        "Total gross transaction value: %.2f",
        fact["gross_transaction_value"].sum(),
    )


if __name__ == "__main__":
    main()
