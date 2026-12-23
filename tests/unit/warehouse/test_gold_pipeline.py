"""Unit tests for the Gold warehouse pipeline."""

import pandas as pd
import pytest

from enterprise_batch_processing.warehouse.gold_pipeline import (
    GoldWarehousePipeline,
)


@pytest.fixture
def sample_transactions() -> pd.DataFrame:
    """Provide sample transaction records for testing."""

    return pd.DataFrame(
        {
            "invoice": ["536365", "536366", "C536367"],
            "stock_code": ["85123A", "71053", "84406B"],
            "description": [
                "WHITE HANGING HEART T-LIGHT HOLDER",
                "WHITE METAL LANTERN",
                "CREAM CUPID HEARTS COAT HANGER",
            ],
            "quantity": [6, 6, -2],
            "invoice_date": pd.to_datetime(
                [
                    "2010-12-01 08:26:00",
                    "2010-12-01 08:28:00",
                    "2010-12-02 09:00:00",
                ]
            ),
            "price": [2.55, 3.39, 2.75],
            "customer_id": pd.Series(
                [17850, 17850, pd.NA],
                dtype="Int64",
            ),
            "country": [
                "United Kingdom",
                "United Kingdom",
                "France",
            ],
        }
    )


def test_build_returns_all_gold_tables(
    sample_transactions: pd.DataFrame,
) -> None:
    """Verify that the pipeline returns all five Gold tables."""

    pipeline = GoldWarehousePipeline()

    result = pipeline.build(sample_transactions)

    assert set(result.keys()) == {
        "dim_product",
        "dim_customer",
        "dim_date",
        "dim_country",
        "fact_sales",
    }


def test_build_preserves_transaction_count(
    sample_transactions: pd.DataFrame,
) -> None:
    """Verify that all transaction rows are retained."""

    pipeline = GoldWarehousePipeline()

    result = pipeline.build(sample_transactions)

    assert len(result["fact_sales"]) == len(sample_transactions)


def test_build_creates_expected_dimension_counts(
    sample_transactions: pd.DataFrame,
) -> None:
    """Verify the number of unique dimension records."""

    pipeline = GoldWarehousePipeline()

    result = pipeline.build(sample_transactions)

    assert len(result["dim_product"]) == 3

    # One identified customer plus one Unknown customer.
    assert len(result["dim_customer"]) == 2

    assert len(result["dim_date"]) == 2
    assert len(result["dim_country"]) == 2


def test_build_maps_transaction_keys(
    sample_transactions: pd.DataFrame,
) -> None:
    """Verify that fact records contain valid dimension keys."""

    pipeline = GoldWarehousePipeline()

    result = pipeline.build(sample_transactions)

    fact = result["fact_sales"]

    assert fact["product_key"].gt(0).all()
    assert fact["date_key"].gt(0).all()
    assert fact["country_key"].gt(0).all()

    # Convert customer keys to a clearly typed integer list.
    customer_keys = fact["customer_key"].astype("int64").tolist()

    # Identified customers use positive surrogate keys.
    assert customer_keys[0] > 0
    assert customer_keys[1] > 0

    # Missing customer IDs use the Unknown key.
    assert customer_keys[2] == 0


def test_build_rejects_empty_transactions() -> None:
    """Verify that an empty transaction dataset is rejected."""

    pipeline = GoldWarehousePipeline()

    with pytest.raises(
        ValueError,
        match="Cannot build the Gold warehouse",
    ):
        pipeline.build(pd.DataFrame())
