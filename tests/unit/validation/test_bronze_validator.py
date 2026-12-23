"""Unit tests for Bronze data validation."""

from pathlib import Path

import pandas as pd
import pytest

from enterprise_batch_processing.validation.bronze_validator import BronzeValidator


@pytest.fixture
def sample_bronze_file(tmp_path: Path) -> Path:
    """Create a sample Bronze Parquet dataset."""
    dataframe = pd.DataFrame(
        {
            "Invoice": ["536365", "536366", "536367", "536368"],
            "StockCode": ["85123A", "71053", "84406B", "84029G"],
            "Description": [
                "WHITE HANGING HEART T-LIGHT HOLDER",
                "WHITE METAL LANTERN",
                "CREAM CUPID HEARTS COAT HANGER",
                "KNITTED UNION FLAG HOT WATER BOTTLE",
            ],
            "Quantity": [6, -2, 0, 10],
            "InvoiceDate": [
                "2010-12-01 08:26:00",
                "2010-12-01 08:28:00",
                "invalid-date",
                "2010-12-01 08:30:00",
            ],
            "Price": [2.55, -1.50, 0.00, 3.39],
            "Customer ID": [17850.0, 17850.0, None, 13047.0],
            "Country": ["United Kingdom"] * 4,
        }
    )

    file_path = tmp_path / "bronze_test.parquet"
    dataframe.to_parquet(file_path, engine="pyarrow", index=False)

    return file_path


def test_validate_bronze_file_successfully(sample_bronze_file: Path) -> None:
    """Verify that Bronze validation returns expected metrics."""
    validator = BronzeValidator()

    report = validator.validate(sample_bronze_file)

    assert report["file_name"] == "bronze_test.parquet"
    assert report["row_count"] == 4
    assert report["column_count"] == 8
    assert report["negative_quantity_rows"] == 1
    assert report["zero_quantity_rows"] == 1
    assert report["negative_price_rows"] == 1
    assert report["zero_price_rows"] == 1
    assert report["invalid_invoice_dates"] == 1


def test_validate_raises_error_when_file_missing(tmp_path: Path) -> None:
    """Verify that a missing Bronze file raises FileNotFoundError."""
    validator = BronzeValidator()
    file_path = tmp_path / "missing.parquet"

    with pytest.raises(FileNotFoundError, match="Bronze file not found"):
        validator.validate(file_path)


def test_validate_raises_error_when_required_columns_missing(
    tmp_path: Path,
) -> None:
    """Verify that missing required columns raise ValueError."""
    dataframe = pd.DataFrame(
        {
            "Invoice": ["536365"],
            "Quantity": [6],
        }
    )

    file_path = tmp_path / "invalid_bronze.parquet"
    dataframe.to_parquet(file_path, engine="pyarrow", index=False)

    validator = BronzeValidator()

    with pytest.raises(ValueError, match="Required columns missing"):
        validator.validate(file_path)


def test_validate_detects_duplicate_rows(tmp_path: Path) -> None:
    """Verify that duplicate records are detected."""
    dataframe = pd.DataFrame(
        {
            "Invoice": ["536365", "536365"],
            "StockCode": ["85123A", "85123A"],
            "Description": ["PRODUCT A", "PRODUCT A"],
            "Quantity": [6, 6],
            "InvoiceDate": ["2010-12-01", "2010-12-01"],
            "Price": [2.55, 2.55],
            "Customer ID": [17850.0, 17850.0],
            "Country": ["United Kingdom", "United Kingdom"],
        }
    )

    file_path = tmp_path / "duplicate_bronze.parquet"
    dataframe.to_parquet(file_path, engine="pyarrow", index=False)

    validator = BronzeValidator()
    report = validator.validate(file_path)

    assert report["duplicate_rows"] == 1
