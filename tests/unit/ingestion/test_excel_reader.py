"""Unit tests for the Excel source reader."""

from pathlib import Path

import pandas as pd
import pytest

from enterprise_batch_processing.ingestion.excel_reader import ExcelReader


def test_read_sheet_successfully(tmp_path: Path) -> None:
    """Verify that an existing worksheet can be read."""
    file_path = tmp_path / "test_data.xlsx"

    expected_data = pd.DataFrame(
        {
            "Invoice": ["536365", "536366"],
            "Quantity": [6, 10],
            "Price": [2.55, 3.39],
        }
    )

    expected_data.to_excel(file_path, index=False, sheet_name="Sales")

    reader = ExcelReader(file_path=file_path)
    actual_data = reader.read_sheet("Sales")

    expected_data = expected_data.astype(
        {
            "Invoice": "string",
            "Quantity": "int64",
            "Price": "float64",
        }
    )

    pd.testing.assert_frame_equal(actual_data, expected_data)


def test_read_sheet_raises_error_when_file_missing(tmp_path: Path) -> None:
    """Verify that a missing Excel file raises FileNotFoundError."""
    file_path = tmp_path / "missing.xlsx"

    reader = ExcelReader(file_path=file_path)

    with pytest.raises(FileNotFoundError, match="Source Excel file not found"):
        reader.read_sheet("Sales")


def test_read_sheet_raises_error_when_sheet_missing(tmp_path: Path) -> None:
    """Verify that a missing worksheet raises ValueError."""
    file_path = tmp_path / "test_data.xlsx"

    pd.DataFrame({"Invoice": ["536365"]}).to_excel(
        file_path,
        index=False,
        sheet_name="Sales",
    )

    reader = ExcelReader(file_path=file_path)

    with pytest.raises(ValueError, match="Worksheet 'Missing' not found"):
        reader.read_sheet("Missing")
