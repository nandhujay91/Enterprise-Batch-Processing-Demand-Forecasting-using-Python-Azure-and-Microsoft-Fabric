"""Unit tests for the sales fact table."""

import pandas as pd
import pytest

from enterprise_batch_processing.warehouse.facts.fact_sales import (
    FactSalesBuilder,
)


@pytest.fixture
def transactions() -> pd.DataFrame:
    """Create sample transaction records."""

    return pd.DataFrame(
        {
            "invoice": ["1001", "C1002", "1003"],
            "stock_code": ["A", "B", "A"],
            "quantity": [2, -1, 3],
            "invoice_date": pd.to_datetime(["2010-12-01", "2010-12-02", "2010-12-03"]),
            "price": [10.0, 5.0, 0.0],
            "customer_id": pd.Series([101, 102, pd.NA], dtype="Int64"),
            "country": ["France", "Germany", "France"],
        }
    )


@pytest.fixture
def product_dimension() -> pd.DataFrame:
    """Create a sample product dimension."""

    return pd.DataFrame(
        {
            "product_key": [1, 2],
            "stock_code": ["A", "B"],
        }
    )


@pytest.fixture
def customer_dimension() -> pd.DataFrame:
    """Create a sample customer dimension."""

    return pd.DataFrame(
        {
            "customer_key": [1, 2],
            "customer_id": pd.Series([101, 102], dtype="Int64"),
        }
    )


@pytest.fixture
def date_dimension() -> pd.DataFrame:
    """Create a sample date dimension."""

    dates = pd.date_range("2010-12-01", periods=3, freq="D")

    return pd.DataFrame(
        {
            "date_key": [20101201, 20101202, 20101203],
            "full_date": dates,
        }
    )


@pytest.fixture
def country_dimension() -> pd.DataFrame:
    """Create a sample country dimension."""

    return pd.DataFrame(
        {
            "country_key": [1, 2],
            "country_name": ["France", "Germany"],
        }
    )


@pytest.fixture
def build_fact(
    transactions: pd.DataFrame,
    product_dimension: pd.DataFrame,
    customer_dimension: pd.DataFrame,
    date_dimension: pd.DataFrame,
    country_dimension: pd.DataFrame,
) -> pd.DataFrame:
    """Build the sample fact table."""

    return FactSalesBuilder().build(
        transactions,
        product_dimension,
        customer_dimension,
        date_dimension,
        country_dimension,
    )


def test_build_preserves_transaction_count(
    build_fact: pd.DataFrame,
    transactions: pd.DataFrame,
) -> None:
    """Verify that all transaction rows are retained."""

    assert len(build_fact) == len(transactions)


def test_build_generates_unique_sales_keys(
    build_fact: pd.DataFrame,
) -> None:
    """Verify that sales keys are unique."""

    assert build_fact["sales_key"].is_unique


def test_build_maps_product_keys(
    build_fact: pd.DataFrame,
) -> None:
    """Verify product dimension mapping."""

    assert build_fact["product_key"].tolist() == [1, 2, 1]


def test_build_maps_customer_keys_and_unknown_member(
    build_fact: pd.DataFrame,
) -> None:
    """Verify customer mapping and unknown customer handling."""

    assert build_fact["customer_key"].tolist() == [1, 2, 0]


def test_build_maps_date_keys(
    build_fact: pd.DataFrame,
) -> None:
    """Verify date dimension mapping."""

    assert build_fact["date_key"].tolist() == [
        20101201,
        20101202,
        20101203,
    ]


def test_build_maps_country_keys(
    build_fact: pd.DataFrame,
) -> None:
    """Verify country dimension mapping."""

    assert build_fact["country_key"].tolist() == [1, 2, 1]


def test_build_calculates_transaction_values(
    build_fact: pd.DataFrame,
) -> None:
    """Verify transaction value calculations."""

    assert build_fact["gross_transaction_value"].tolist() == [
        20.0,
        -5.0,
        0.0,
    ]


def test_build_classifies_transaction_types(
    build_fact: pd.DataFrame,
) -> None:
    """Verify transaction classifications."""

    assert build_fact["transaction_type"].tolist() == [
        "SALE",
        "CANCELLATION",
        "ADJUSTMENT",
    ]


def test_build_returns_expected_columns(
    build_fact: pd.DataFrame,
) -> None:
    """Verify the fact table schema."""

    assert build_fact.columns.tolist() == FactSalesBuilder.OUTPUT_COLUMNS


def test_build_rejects_missing_transaction_columns(
    transactions: pd.DataFrame,
    product_dimension: pd.DataFrame,
    customer_dimension: pd.DataFrame,
    date_dimension: pd.DataFrame,
    country_dimension: pd.DataFrame,
) -> None:
    """Verify missing transaction columns are rejected."""

    invalid_transactions = transactions.drop(columns=["invoice"])

    with pytest.raises(ValueError, match="Missing transaction columns"):
        FactSalesBuilder().build(
            invalid_transactions,
            product_dimension,
            customer_dimension,
            date_dimension,
            country_dimension,
        )
