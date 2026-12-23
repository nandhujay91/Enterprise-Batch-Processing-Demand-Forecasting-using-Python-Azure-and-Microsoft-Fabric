"""Unit tests for the product dimension builder."""

import pandas as pd
import pytest

from enterprise_batch_processing.warehouse.dimensions.product_dimension import (
    ProductDimensionBuilder,
)


@pytest.fixture
def builder() -> ProductDimensionBuilder:
    return ProductDimensionBuilder()


def test_build_creates_unique_products(
    builder: ProductDimensionBuilder,
) -> None:
    dataframe = pd.DataFrame(
        {
            "stock_code": ["10001", "10002", "10001"],
            "description": ["Product A", "Product B", "Product A"],
        }
    )

    result = builder.build(dataframe)

    assert len(result) == 2
    assert result["stock_code"].is_unique
    assert result["product_key"].tolist() == [1, 2]


def test_build_removes_missing_stock_codes(
    builder: ProductDimensionBuilder,
) -> None:
    dataframe = pd.DataFrame(
        {
            "stock_code": ["10001", None, ""],
            "description": ["Product A", "Product B", "Product C"],
        }
    )

    result = builder.build(dataframe)

    assert len(result) == 1
    assert result.iloc[0]["stock_code"] == "10001"


def test_build_trims_whitespace(
    builder: ProductDimensionBuilder,
) -> None:
    dataframe = pd.DataFrame(
        {
            "stock_code": [" 10001 "],
            "description": [" Product A "],
        }
    )

    result = builder.build(dataframe)

    assert result.iloc[0]["stock_code"] == "10001"
    assert result.iloc[0]["description"] == "Product A"


def test_build_prefers_non_empty_description(
    builder: ProductDimensionBuilder,
) -> None:
    dataframe = pd.DataFrame(
        {
            "stock_code": ["10001", "10001"],
            "description": [None, "Product A"],
        }
    )

    result = builder.build(dataframe)

    assert result.iloc[0]["description"] == "Product A"


def test_build_raises_error_for_missing_columns(
    builder: ProductDimensionBuilder,
) -> None:
    dataframe = pd.DataFrame(
        {
            "stock_code": ["10001"],
        }
    )

    with pytest.raises(ValueError, match="Missing required columns"):
        builder.build(dataframe)


def test_build_returns_expected_columns(
    builder: ProductDimensionBuilder,
) -> None:
    dataframe = pd.DataFrame(
        {
            "stock_code": ["10001"],
            "description": ["Product A"],
            "quantity": [10],
        }
    )

    result = builder.build(dataframe)

    assert result.columns.tolist() == [
        "product_key",
        "stock_code",
        "description",
    ]
