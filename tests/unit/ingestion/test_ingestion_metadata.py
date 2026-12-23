"""Unit tests for ingestion metadata."""

from datetime import UTC
from pathlib import Path

from enterprise_batch_processing.ingestion.ingestion_metadata import (
    IngestionMetadata,
)


def test_create_ingestion_metadata() -> None:
    """Verify metadata is created with the expected values."""
    source_path = Path("data/raw/online_retail_II.xlsx")

    metadata = IngestionMetadata.create(
        source_path=source_path,
        sheet_name="Year 2009-2010",
        row_count=525461,
        column_count=8,
    )

    assert metadata.source_file == "online_retail_II.xlsx"
    assert metadata.sheet_name == "Year 2009-2010"
    assert metadata.row_count == 525461
    assert metadata.column_count == 8
    assert metadata.status == "success"
    assert metadata.error_message is None
    assert metadata.ingestion_timestamp.tzinfo == UTC


def test_metadata_is_immutable() -> None:
    """Verify metadata cannot be modified after creation."""
    metadata = IngestionMetadata.create(
        source_path=Path("online_retail_II.xlsx"),
        sheet_name="Year 2009-2010",
        row_count=100,
        column_count=8,
    )

    try:
        metadata.row_count = 200
    except Exception as exc:
        assert exc.__class__.__name__ == "ValidationError"
    else:
        raise AssertionError("Metadata should be immutable")
