"""Write ingested source data to the Bronze layer."""

import logging
from pathlib import Path, PureWindowsPath

import pandas as pd

from enterprise_batch_processing.config.settings import settings

logger = logging.getLogger(__name__)


class BronzeWriter:
    """Persist raw ingested DataFrames as Parquet files."""

    def __init__(self, output_dir: Path | None = None) -> None:
        self.output_dir = (
            output_dir if output_dir is not None else settings.bronze_data_dir
        )

    def write(
        self,
        dataframe: pd.DataFrame,
        dataset_name: str,
    ) -> Path:
        """Write a DataFrame to the Bronze layer in Parquet format."""
        if not dataset_name.strip():
            raise ValueError("Dataset name cannot be empty.")

        if (
            Path(dataset_name).name != dataset_name
            or PureWindowsPath(dataset_name).name != dataset_name
        ):
            raise ValueError("Dataset name must not contain directory paths.")

        self.output_dir.mkdir(parents=True, exist_ok=True)

        output_path = self.output_dir / f"{dataset_name}.parquet"

        dataframe.to_parquet(
            output_path,
            engine="pyarrow",
            index=False,
        )

        logger.info(
            "Bronze dataset written successfully: %s (%d rows, %d columns)",
            output_path,
            len(dataframe),
            len(dataframe.columns),
        )

        return output_path
