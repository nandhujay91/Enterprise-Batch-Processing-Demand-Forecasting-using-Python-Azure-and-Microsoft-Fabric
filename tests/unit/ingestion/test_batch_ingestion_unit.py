"""Unit tests for batch ingestion."""

from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd

from enterprise_batch_processing.ingestion.batch_ingestion import BatchIngestion
from enterprise_batch_processing.ingestion.ingestion_metadata import (
    IngestionMetadata,
)


def test_batch_ingestion_processes_all_worksheets(tmp_path: Path) -> None:
    """Verify all configured worksheets are ingested into Bronze."""
    batch_ingestion = BatchIngestion()

    dataframe = pd.DataFrame(
        {
            "Invoice": [536365, 536366],
            "Quantity": [6, 10],
        }
    )

    metadata = IngestionMetadata(
        source_file="online_retail_II.xlsx",
        sheet_name="Year 2009-2010",
        row_count=2,
        column_count=2,
    )

    batch_ingestion.ingestion_service = MagicMock()
    batch_ingestion.bronze_writer = MagicMock()

    batch_ingestion.ingestion_service.ingest_sheet.return_value = (
        dataframe,
        metadata,
    )

    batch_ingestion.bronze_writer.write.side_effect = [
        tmp_path / "online_retail_2009_2010.parquet",
        tmp_path / "online_retail_2010_2011.parquet",
    ]

    output_paths = batch_ingestion.run()

    assert len(output_paths) == 2

    assert batch_ingestion.ingestion_service.ingest_sheet.call_count == 2

    assert batch_ingestion.bronze_writer.write.call_count == 2

    batch_ingestion.ingestion_service.ingest_sheet.assert_any_call("Year 2009-2010")

    batch_ingestion.ingestion_service.ingest_sheet.assert_any_call("Year 2010-2011")
