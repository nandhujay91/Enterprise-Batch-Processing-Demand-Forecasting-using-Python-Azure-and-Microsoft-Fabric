"""Unit tests for the date dimension builder."""

import pytest

from enterprise_batch_processing.warehouse.dimensions.date_dimension import (
    DateDimensionBuilder,
)


@pytest.fixture
def builder() -> DateDimensionBuilder:
    return DateDimensionBuilder()


def test_build_generates_inclusive_date_range(
    builder: DateDimensionBuilder,
) -> None:
    result = builder.build("2026-01-01", "2026-01-03")

    assert len(result) == 3
    assert result["full_date"].dt.strftime("%Y-%m-%d").tolist() == [
        "2026-01-01",
        "2026-01-02",
        "2026-01-03",
    ]


def test_build_generates_correct_date_key(
    builder: DateDimensionBuilder,
) -> None:
    result = builder.build("2026-12-23", "2026-12-23")

    assert result.iloc[0]["date_key"] == 20261223


def test_build_generates_correct_calendar_attributes(
    builder: DateDimensionBuilder,
) -> None:
    result = builder.build("2026-12-23", "2026-12-23")

    row = result.iloc[0]

    assert row["day"] == 23
    assert row["month"] == 12
    assert row["month_name"] == "December"
    assert row["quarter"] == 4
    assert row["year"] == 2026
    assert row["weekday"] == "Wednesday"


def test_build_handles_leap_year(
    builder: DateDimensionBuilder,
) -> None:
    result = builder.build("2024-02-28", "2024-03-01")

    assert len(result) == 3
    assert result["full_date"].dt.day.tolist() == [28, 29, 1]


def test_build_raises_error_when_start_date_is_after_end_date(
    builder: DateDimensionBuilder,
) -> None:
    with pytest.raises(ValueError, match="Start date cannot be after end date"):
        builder.build("2026-12-31", "2026-01-01")


def test_build_raises_error_for_invalid_dates(
    builder: DateDimensionBuilder,
) -> None:
    with pytest.raises(ValueError, match="valid dates"):
        builder.build("invalid-date", "2026-12-31")


def test_build_returns_expected_columns(
    builder: DateDimensionBuilder,
) -> None:
    result = builder.build("2026-01-01", "2026-01-01")

    assert result.columns.tolist() == [
        "date_key",
        "full_date",
        "day",
        "month",
        "month_name",
        "quarter",
        "year",
        "weekday",
    ]


def test_build_creates_unique_date_keys(
    builder: DateDimensionBuilder,
) -> None:
    result = builder.build("2026-01-01", "2026-01-31")

    assert result["date_key"].is_unique
