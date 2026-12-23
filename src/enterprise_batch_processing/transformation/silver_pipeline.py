"""Orchestrate Bronze-to-Silver data transformation."""

import logging
from pathlib import Path

import pandas as pd

from enterprise_batch_processing.config.settings import settings
from enterprise_batch_processing.transformation.silver_transformer import (
    SilverTransformer,
)
from enterprise_batch_processing.transformation.silver_writer import SilverWriter

logger = logging.getLogger(__name__)


class SilverPipeline:
    """Coordinate Bronze data transformation and Silver storage."""

    def __init__(
        self,
        bronze_dir: Path | None = None,
        silver_dir: Path | None = None,
    ) -> None:
        self.bronze_dir = (
            bronze_dir if bronze_dir is not None else settings.bronze_data_dir
        )
        self.transformer = SilverTransformer()
        self.writer = SilverWriter(output_dir=silver_dir)

    def run(self) -> list[Path]:
        """Transform all Bronze Parquet datasets and save them to Silver."""
        bronze_files = sorted(self.bronze_dir.glob("*.parquet"))

        if not bronze_files:
            raise FileNotFoundError(
                f"No Parquet files found in Bronze directory: {self.bronze_dir}"
            )

        output_paths: list[Path] = []

        for bronze_file in bronze_files:
            logger.info("Processing Bronze dataset: %s", bronze_file.name)

            bronze_dataframe = pd.read_parquet(
                bronze_file,
                engine="pyarrow",
            )

            silver_dataframe = self.transformer.transform(bronze_dataframe)

            dataset_name = bronze_file.stem

            output_path = self.writer.write(
                silver_dataframe,
                dataset_name,
            )

            output_paths.append(output_path)

            logger.info(
                "Silver processing completed: %s | Rows: %d | Columns: %d",
                output_path.name,
                len(silver_dataframe),
                len(silver_dataframe.columns),
            )

        logger.info(
            "Silver pipeline completed successfully. Datasets processed: %d",
            len(output_paths),
        )

        return output_paths
