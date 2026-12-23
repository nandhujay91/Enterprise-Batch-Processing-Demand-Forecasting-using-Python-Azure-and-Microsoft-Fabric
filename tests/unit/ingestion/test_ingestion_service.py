"""Unit tests for the ingestion service."""

from pathlib import Path

import pandas as pd
import pytest

from enterprise_batch_processing.ingestion.ingestion_service import (
    IngestionService,
)


def test_ingest_sheet_successfully(tmp_path: Path) -> None:
    """Verify worksheet ingestion and metadata generation."""
    file_path = tmp_path / "test_data.xlsx"

    expected_data = pd.DataFrame(
        {
            "Invoice": pd.Series(
                ["536365", "536366"],
                dtype="string",
            ),
            "Quantity": [6, 10],
            "Price": [2.55, 3.39],
        }
    )

    expected_data.to_excel(
        file_path,
        index=False,
        sheet_name="Sales",
    )

    service = IngestionService(file_path=file_path)
    actual_data, metadata = service.ingest_sheet("Sales")

    pd.testing.assert_frame_equal(actual_data, expected_data)

    assert metadata.source_file == "test_data.xlsx"
    assert metadata.sheet_name == "Sales"
    assert metadata.row_count == 2
    assert metadata.column_count == 3
    assert metadata.status == "success"
    assert metadata.error_message is None


def test_ingest_sheet_raises_error_for_missing_file(
    tmp_path: Path,
) -> None:
    """Verify ingestion fails when the source file is missing."""
    file_path = tmp_path / "missing.xlsx"

    service = IngestionService(file_path=file_path)

    with pytest.raises(FileNotFoundError):
        service.ingest_sheet("Sales")
