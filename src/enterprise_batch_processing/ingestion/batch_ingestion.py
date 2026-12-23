"""Orchestrate batch ingestion from Excel to the Bronze layer."""

import logging
from pathlib import Path

from enterprise_batch_processing.ingestion.bronze_writer import BronzeWriter
from enterprise_batch_processing.ingestion.ingestion_service import IngestionService

logger = logging.getLogger(__name__)


class BatchIngestion:
    """Coordinate ingestion of all source worksheets into Bronze."""

    SHEET_CONFIG = {
        "Year 2009-2010": "online_retail_2009_2010",
        "Year 2010-2011": "online_retail_2010_2011",
    }

    def __init__(self, file_path: Path | None = None) -> None:
        self.ingestion_service = IngestionService(file_path=file_path)
        self.bronze_writer = BronzeWriter()

    def run(self) -> list[Path]:
        """Ingest all configured worksheets into the Bronze layer."""
        output_paths: list[Path] = []

        for sheet_name, dataset_name in self.SHEET_CONFIG.items():
            logger.info("Processing worksheet: %s", sheet_name)

            dataframe, metadata = self.ingestion_service.ingest_sheet(sheet_name)

            output_path = self.bronze_writer.write(dataframe, dataset_name)
            output_paths.append(output_path)

            logger.info(
                "Completed ingestion: %s | Rows: %d | Columns: %d",
                metadata.sheet_name,
                metadata.row_count,
                metadata.column_count,
            )

        logger.info("Batch ingestion completed successfully.")

        return output_paths
