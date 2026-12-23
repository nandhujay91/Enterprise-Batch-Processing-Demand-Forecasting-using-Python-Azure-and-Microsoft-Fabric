"""Unit tests for the customer dimension builder."""

import pandas as pd
import pytest

from enterprise_batch_processing.warehouse.dimensions.customer_dimension import (
    CustomerDimensionBuilder,
)


@pytest.fixture
def builder() -> CustomerDimensionBuilder:
    return CustomerDimensionBuilder()


def test_build_creates_unique_customers(
    builder: CustomerDimensionBuilder,
) -> None:
    dataframe = pd.DataFrame(
        {
            "customer_id": [1001, 1002, 1001, 1003],
        }
    )

    result = builder.build(dataframe)

    # Three identified customers plus one Unknown customer.
    assert len(result) == 4
    assert result["customer_id"].dropna().nunique() == 3

    # Unknown customer must have surrogate key 0.
    assert result.iloc[0]["customer_key"] == 0
    assert pd.isna(result.iloc[0]["customer_id"])

    # All identified customer IDs must be unique.
    identified_customers = result["customer_id"].dropna()
    assert identified_customers.is_unique

    # Surrogate keys: Unknown = 0, identified customers = 1, 2, 3.
    assert result["customer_key"].tolist() == [0, 1, 2, 3]


def test_build_removes_missing_customer_ids(
    builder: CustomerDimensionBuilder,
) -> None:
    dataframe = pd.DataFrame(
        {
            "customer_id": [1001, None, 1002, None],
        }
    )

    result = builder.build(dataframe)

    # Missing IDs are represented by one Unknown customer.
    assert len(result) == 3
    assert result["customer_id"].dropna().tolist() == [1001, 1002]

    # The Unknown customer is assigned key 0.
    assert result.iloc[0]["customer_key"] == 0
    assert pd.isna(result.iloc[0]["customer_id"])


def test_build_sorts_customer_ids(
    builder: CustomerDimensionBuilder,
) -> None:
    dataframe = pd.DataFrame(
        {
            "customer_id": [1003, 1001, 1002],
        }
    )

    result = builder.build(dataframe)

    assert result["customer_id"].dropna().tolist() == [
        1001,
        1002,
        1003,
    ]


def test_build_raises_error_for_missing_columns(
    builder: CustomerDimensionBuilder,
) -> None:
    dataframe = pd.DataFrame(
        {
            "stock_code": ["10001"],
        }
    )

    with pytest.raises(ValueError, match="Missing required columns"):
        builder.build(dataframe)


def test_build_returns_expected_columns(
    builder: CustomerDimensionBuilder,
) -> None:
    dataframe = pd.DataFrame(
        {
            "customer_id": [1001],
            "country": ["United Kingdom"],
        }
    )

    result = builder.build(dataframe)

    assert result.columns.tolist() == [
        "customer_key",
        "customer_id",
    ]


def test_build_handles_empty_dataframe(
    builder: CustomerDimensionBuilder,
) -> None:
    dataframe = pd.DataFrame(
        {
            "customer_id": pd.Series(dtype="Int64"),
        }
    )

    result = builder.build(dataframe)

    # Even an empty input produces the Unknown customer member.
    assert len(result) == 1
    assert result.iloc[0]["customer_key"] == 0
    assert pd.isna(result.iloc[0]["customer_id"])

    assert result.columns.tolist() == [
        "customer_key",
        "customer_id",
    ]
