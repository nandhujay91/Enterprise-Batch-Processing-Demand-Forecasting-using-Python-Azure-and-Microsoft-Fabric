"""Service layer for batch data ingestion."""

import logging
from pathlib import Path

import pandas as pd

from enterprise_batch_processing.ingestion.excel_reader import ExcelReader
from enterprise_batch_processing.ingestion.ingestion_metadata import (
    IngestionMetadata,
)

logger = logging.getLogger(__name__)


class IngestionService:
    """Coordinate worksheet ingestion and metadata generation."""

    def __init__(self, file_path: Path | None = None) -> None:
        self.reader = ExcelReader(file_path=file_path)

    def ingest_sheet(
        self,
        sheet_name: str,
    ) -> tuple[pd.DataFrame, IngestionMetadata]:
        """Read a worksheet and generate its ingestion metadata."""
        logger.info("Starting ingestion for worksheet: %s", sheet_name)

        dataframe = self.reader.read_sheet(sheet_name)

        metadata = IngestionMetadata.create(
            source_path=self.reader.file_path,
            sheet_name=sheet_name,
            row_count=len(dataframe),
            column_count=len(dataframe.columns),
        )

        logger.info(
            "Successfully ingested worksheet '%s': %d rows, %d columns",
            sheet_name,
            metadata.row_count,
            metadata.column_count,
        )

        return dataframe, metadata
