"""Create chronological forecasting data splits."""

import logging

import pandas as pd

from enterprise_batch_processing.config.settings import settings
from enterprise_batch_processing.features.forecasting_split import (
    ForecastingDataSplitter,
)

LOGGER = logging.getLogger(__name__)


def main() -> None:
    """Split forecasting data and save the three datasets."""

    logging.basicConfig(
        level=settings.log_level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    LOGGER.info("Starting chronological forecasting split")

    input_path = settings.gold_data_dir / "forecasting_dataset.parquet"

    if not input_path.exists():
        raise FileNotFoundError(
            f"Forecasting dataset not found: {input_path}. "
            "Run build_forecasting_dataset.py first."
        )

    forecasting_data = pd.read_parquet(input_path)

    LOGGER.info("Loaded forecasting dataset: %s rows", len(forecasting_data))

    splitter = ForecastingDataSplitter(
        training_end="2011-07-01",
        validation_end="2011-09-01",
        test_end="2011-12-01",
    )

    splits = splitter.split(forecasting_data)

    output_dir = settings.gold_data_dir / "splits"
    output_dir.mkdir(parents=True, exist_ok=True)

    datasets = {
        "train": splits.train,
        "validation": splits.validation,
        "test": splits.test,
    }

    for name, dataset in datasets.items():
        output_path = output_dir / f"{name}.parquet"

        dataset.to_parquet(
            output_path,
            index=False,
        )

        LOGGER.info(
            "%s | Rows: %s | Products: %s | Date range: %s to %s",
            name.upper(),
            len(dataset),
            dataset["product_key"].nunique(),
            dataset["month_start"].min(),
            dataset["month_start"].max(),
        )

        LOGGER.info("Saved: %s", output_path)

    LOGGER.info("Chronological forecasting split completed successfully")


if __name__ == "__main__":
    main()
