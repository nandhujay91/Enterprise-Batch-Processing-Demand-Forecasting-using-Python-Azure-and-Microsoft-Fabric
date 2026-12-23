"""Unit tests for monthly demand aggregation."""

import pandas as pd
import pytest

from enterprise_batch_processing.features.monthly_demand import (
    MonthlyDemandBuilder,
)


@pytest.fixture
def builder() -> MonthlyDemandBuilder:
    """Create a monthly demand builder."""
    return MonthlyDemandBuilder()


@pytest.fixture
def sample_fact_sales() -> pd.DataFrame:
    """Create sample sales, cancellation and adjustment records."""
    return pd.DataFrame(
        {
            "product_key": [1, 1, 1, 2, 1],
            "date_key": [20240101, 20240115, 20240201, 20240110, 20240120],
            "invoice": ["INV001", "INV002", "INV003", "INV004", "CINV005"],
            "quantity": [10, 5, 8, 4, -2],
            "transaction_type": [
                "SALE",
                "SALE",
                "SALE",
                "SALE",
                "CANCELLATION",
            ],
        }
    )


@pytest.fixture
def sample_dim_product() -> pd.DataFrame:
    """Create a sample product dimension."""
    return pd.DataFrame(
        {
            "product_key": [1, 2],
            "stock_code": ["P001", "P002"],
            "description": ["Product One", "Product Two"],
        }
    )


@pytest.fixture
def sample_dim_date() -> pd.DataFrame:
    """Create a sample date dimension."""
    return pd.DataFrame(
        {
            "date_key": [20240101, 20240115, 20240120, 20240201, 20240110],
            "year": [2024, 2024, 2024, 2024, 2024],
            "month": [1, 1, 1, 2, 1],
        }
    )


def test_build_monthly_demand_aggregates_correctly(
    builder: MonthlyDemandBuilder,
    sample_fact_sales: pd.DataFrame,
    sample_dim_product: pd.DataFrame,
    sample_dim_date: pd.DataFrame,
) -> None:
    """Verify product-level monthly demand aggregation."""

    result = builder.build(
        sample_fact_sales,
        sample_dim_product,
        sample_dim_date,
    )

    product_one_january = result.loc[
        (result["stock_code"] == "P001")
        & (result["year"] == 2024)
        & (result["month"] == 1)
    ].iloc[0]

    assert product_one_january["monthly_units_sold"] == 15
    assert product_one_january["unique_invoices"] == 2
    assert product_one_january["sales_transaction_lines"] == 2


def test_build_excludes_cancellations(
    builder: MonthlyDemandBuilder,
    sample_fact_sales: pd.DataFrame,
    sample_dim_product: pd.DataFrame,
    sample_dim_date: pd.DataFrame,
) -> None:
    """Verify cancellation transactions are excluded."""

    result = builder.build(
        sample_fact_sales,
        sample_dim_product,
        sample_dim_date,
    )

    product_one_january = result.loc[
        (result["stock_code"] == "P001") & (result["month"] == 1)
    ].iloc[0]

    assert product_one_january["monthly_units_sold"] == 15
    assert product_one_january["monthly_units_sold"] != 13


def test_build_creates_unique_product_month_records(
    builder: MonthlyDemandBuilder,
    sample_fact_sales: pd.DataFrame,
    sample_dim_product: pd.DataFrame,
    sample_dim_date: pd.DataFrame,
) -> None:
    """Verify there is only one row per product and month."""

    result = builder.build(
        sample_fact_sales,
        sample_dim_product,
        sample_dim_date,
    )

    assert not result.duplicated(subset=["product_key", "year", "month"]).any()


def test_build_rejects_missing_fact_columns(
    builder: MonthlyDemandBuilder,
    sample_dim_product: pd.DataFrame,
    sample_dim_date: pd.DataFrame,
) -> None:
    """Verify missing required fact columns raise an error."""

    incomplete_fact = pd.DataFrame({"product_key": [1]})

    with pytest.raises(ValueError, match="missing required columns"):
        builder.build(
            incomplete_fact,
            sample_dim_product,
            sample_dim_date,
        )


def test_build_rejects_duplicate_product_keys(
    builder: MonthlyDemandBuilder,
    sample_fact_sales: pd.DataFrame,
    sample_dim_date: pd.DataFrame,
) -> None:
    """Verify duplicate product dimension keys are rejected."""

    duplicate_products = pd.DataFrame(
        {
            "product_key": [1, 1, 2],
            "stock_code": ["P001", "P001", "P002"],
            "description": ["Product One", "Product One", "Product Two"],
        }
    )

    with pytest.raises(ValueError, match="Duplicate product_key"):
        builder.build(
            sample_fact_sales,
            duplicate_products,
            sample_dim_date,
        )
