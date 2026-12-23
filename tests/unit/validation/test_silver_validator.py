"""Unit tests for the Silver validator."""

from pathlib import Path

import pandas as pd
import pytest

from enterprise_batch_processing.validation.silver_validator import SilverValidator


@pytest.fixture
def sample_silver_data() -> pd.DataFrame:
    """Create sample Silver data for testing."""
    return pd.DataFrame(
        {
            "invoice": pd.Series(["536365", "536366", "536367"], dtype="string"),
            "stock_code": pd.Series(["85123A", "71053", "84406B"], dtype="string"),
            "description": pd.Series(
                ["Product A", None, "Product C"],
                dtype="string",
            ),
            "quantity": pd.Series([6, -2, 8], dtype="Int64"),
            "invoice_date": pd.to_datetime(
                [
                    "2010-12-01 08:26:00",
                    "2010-12-01 08:28:00",
                    "2010-12-01 08:34:00",
                ]
            ),
            "price": [2.55, 0.0, 2.75],
            "customer_id": pd.Series([17850, None, 13047], dtype="Int64"),
            "country": pd.Series(
                ["United Kingdom", "France", "Germany"],
                dtype="string",
            ),
        }
    )


def test_validates_silver_file_successfully(
    tmp_path: Path,
    sample_silver_data: pd.DataFrame,
) -> None:
    """Verify that a Silver file is validated successfully."""
    file_path = tmp_path / "silver.parquet"
    sample_silver_data.to_parquet(file_path, index=False)

    report = SilverValidator().validate(file_path)

    assert report["row_count"] == 3
    assert report["column_count"] == 8
    assert report["dtype_mismatches"] == {}


def test_raises_error_when_file_is_missing(tmp_path: Path) -> None:
    """Verify that a missing Silver file raises an error."""
    file_path = tmp_path / "missing.parquet"

    with pytest.raises(FileNotFoundError, match="Silver file not found"):
        SilverValidator().validate(file_path)


def test_detects_missing_required_columns(tmp_path: Path) -> None:
    """Verify that missing required columns are detected."""
    file_path = tmp_path / "invalid_silver.parquet"

    pd.DataFrame({"invoice": ["536365"], "quantity": [6]}).to_parquet(
        file_path,
        index=False,
    )

    with pytest.raises(ValueError, match="Required columns missing"):
        SilverValidator().validate(file_path)


def test_detects_duplicate_rows(
    tmp_path: Path,
    sample_silver_data: pd.DataFrame,
) -> None:
    """Verify that duplicate rows are detected."""
    duplicated_data = pd.concat(
        [sample_silver_data, sample_silver_data.iloc[[0]]],
        ignore_index=True,
    )
    file_path = tmp_path / "duplicates.parquet"
    duplicated_data.to_parquet(file_path, index=False)

    report = SilverValidator().validate(file_path)

    assert report["duplicate_rows"] == 1


def test_reports_missing_values(
    tmp_path: Path,
    sample_silver_data: pd.DataFrame,
) -> None:
    """Verify that missing values are reported."""
    file_path = tmp_path / "missing_values.parquet"
    sample_silver_data.to_parquet(file_path, index=False)

    report = SilverValidator().validate(file_path)
    missing_values = report["missing_values"]

    assert isinstance(missing_values, dict)
    assert missing_values["description"] == 1
    assert missing_values["customer_id"] == 1


def test_detects_negative_and_zero_values(
    tmp_path: Path,
    sample_silver_data: pd.DataFrame,
) -> None:
    """Verify that negative and zero values are reported."""
    file_path = tmp_path / "numeric_checks.parquet"
    sample_silver_data.to_parquet(file_path, index=False)

    report = SilverValidator().validate(file_path)

    assert report["negative_quantity_rows"] == 1
    assert report["zero_quantity_rows"] == 0
    assert report["negative_price_rows"] == 0
    assert report["zero_price_rows"] == 1


def test_detects_data_type_mismatches(
    tmp_path: Path,
    sample_silver_data: pd.DataFrame,
) -> None:
    """Verify that unexpected data types are detected."""
    invalid_data = sample_silver_data.copy()
    invalid_data["quantity"] = invalid_data["quantity"].astype("float64")

    file_path = tmp_path / "dtype_mismatch.parquet"
    invalid_data.to_parquet(file_path, index=False)

    report = SilverValidator().validate(file_path)

    mismatches = report["dtype_mismatches"]

    assert isinstance(mismatches, dict)
    assert "quantity" in mismatches
