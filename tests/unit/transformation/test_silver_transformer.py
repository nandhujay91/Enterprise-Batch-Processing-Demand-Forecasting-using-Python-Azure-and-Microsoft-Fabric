
"""Unit tests for the Silver transformer."""

import pandas as pd
import pytest

from enterprise_batch_processing.transformation.silver_transformer import (
    SilverTransformer,
)


@pytest.fixture
def sample_bronze_data() -> pd.DataFrame:
    """Create sample Bronze data for testing."""
    return pd.DataFrame(
        {
            "Invoice": ["536365", "C536366", "536367"],
            "StockCode": ["85123A", "71053", "84406B"],
            "Description": ["Product A", None, "Product C"],
            "Quantity": [6, -2, 8],
            "InvoiceDate": [
                "2010-12-01 08:26:00",
                "2010-12-01 08:28:00",
                "2010-12-01 08:34:00",
            ],
            "Price": [2.55, 3.39, 2.75],
            "Customer ID": [17850, None, 13047],
            "Country": ["United Kingdom", "France", "Germany"],
        }
    )


def test_standardizes_column_names(sample_bronze_data: pd.DataFrame) -> None:
    """Verify that column names are standardized."""
    result = SilverTransformer().transform(sample_bronze_data)

    expected_columns = [
        "invoice",
        "stock_code",
        "description",
        "quantity",
        "invoice_date",
        "price",
        "customer_id",
        "country",
    ]

    assert result.columns.tolist() == expected_columns


def test_converts_data_types(sample_bronze_data: pd.DataFrame) -> None:
    """Verify that Silver columns use the expected data types."""
    result = SilverTransformer().transform(sample_bronze_data)

    assert isinstance(result["invoice"].dtype, pd.StringDtype)
    assert isinstance(result["stock_code"].dtype, pd.StringDtype)
    assert isinstance(result["description"].dtype, pd.StringDtype)
    assert str(result["quantity"].dtype) == "Int64"
    assert pd.api.types.is_datetime64_any_dtype(result["invoice_date"])
    assert result["price"].dtype == "float64"
    assert str(result["customer_id"].dtype) == "Int64"
    assert isinstance(result["country"].dtype, pd.StringDtype)


def test_preserves_missing_customer_ids(
    sample_bronze_data: pd.DataFrame,
) -> None:
    """Verify that missing Customer IDs are preserved."""
    result = SilverTransformer().transform(sample_bronze_data)

    assert result["customer_id"].isna().sum() == 1


def test_preserves_negative_quantities(
    sample_bronze_data: pd.DataFrame,
) -> None:
    """Verify that negative quantities are preserved."""
    result = SilverTransformer().transform(sample_bronze_data)

    assert -2 in result["quantity"].tolist()


def test_does_not_modify_original_dataframe(
    sample_bronze_data: pd.DataFrame,
) -> None:
    """Verify that the original Bronze DataFrame remains unchanged."""
    original = sample_bronze_data.copy(deep=True)

    SilverTransformer().transform(sample_bronze_data)

    pd.testing.assert_frame_equal(sample_bronze_data, original)
