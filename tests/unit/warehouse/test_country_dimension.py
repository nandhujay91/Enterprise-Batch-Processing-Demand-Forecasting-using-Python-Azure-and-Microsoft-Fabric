"""Unit tests for the country dimension."""

import pandas as pd
import pytest

from enterprise_batch_processing.warehouse.dimensions.country_dimension import (
    CountryDimensionBuilder,
)


def test_build_returns_unique_countries() -> None:
    """Verify that duplicate countries are removed."""

    dataframe = pd.DataFrame(
        {
            "country": ["France", "Germany", "France", "India"],
        }
    )

    result = CountryDimensionBuilder().build(dataframe)

    assert len(result) == 3
    assert result["country_name"].is_unique


def test_build_removes_missing_countries() -> None:
    """Verify that missing country values are excluded."""

    dataframe = pd.DataFrame(
        {
            "country": ["France", None, "Germany"],
        }
    )

    result = CountryDimensionBuilder().build(dataframe)

    assert result["country_name"].tolist() == ["France", "Germany"]


def test_build_removes_blank_countries() -> None:
    """Verify that blank country values are excluded."""

    dataframe = pd.DataFrame(
        {
            "country": ["France", "", "   ", "Germany"],
        }
    )

    result = CountryDimensionBuilder().build(dataframe)

    assert result["country_name"].tolist() == ["France", "Germany"]


def test_build_trims_country_whitespace() -> None:
    """Verify that country names are trimmed."""

    dataframe = pd.DataFrame(
        {
            "country": [" France ", " Germany "],
        }
    )

    result = CountryDimensionBuilder().build(dataframe)

    assert result["country_name"].tolist() == ["France", "Germany"]


def test_build_generates_unique_surrogate_keys() -> None:
    """Verify that country keys are unique and sequential."""

    dataframe = pd.DataFrame(
        {
            "country": ["France", "Germany", "India"],
        }
    )

    result = CountryDimensionBuilder().build(dataframe)

    assert result["country_key"].is_unique
    assert result["country_key"].tolist() == [1, 2, 3]


def test_build_raises_error_when_country_column_is_missing() -> None:
    """Verify that missing required columns raise an error."""

    dataframe = pd.DataFrame(
        {
            "customer_id": [1001, 1002],
        }
    )

    with pytest.raises(ValueError, match="Missing required columns"):
        CountryDimensionBuilder().build(dataframe)


def test_build_returns_expected_columns() -> None:
    """Verify the output schema."""

    dataframe = pd.DataFrame(
        {
            "country": ["France", "India"],
        }
    )

    result = CountryDimensionBuilder().build(dataframe)

    assert result.columns.tolist() == [
        "country_key",
        "country_name",
    ]


def test_build_handles_empty_dataframe() -> None:
    """Verify that an empty input produces an empty dimension."""

    dataframe = pd.DataFrame(
        {
            "country": pd.Series(dtype="string"),
        }
    )

    result = CountryDimensionBuilder().build(dataframe)

    assert result.empty
    assert result.columns.tolist() == [
        "country_key",
        "country_name",
    ]
