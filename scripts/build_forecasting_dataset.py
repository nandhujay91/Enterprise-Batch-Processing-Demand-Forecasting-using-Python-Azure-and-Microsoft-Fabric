"""Build the complete forecasting dataset from monthly demand data."""

import logging

import pandas as pd

from enterprise_batch_processing.config.settings import settings
from enterprise_batch_processing.features.forecasting_dataset import (
    ForecastingDatasetBuilder,
)

LOGGER = logging.getLogger(__name__)


def main() -> None:
    """Build and save the complete monthly forecasting dataset."""

    logging.basicConfig(
        level=settings.log_level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    LOGGER.info("Starting forecasting dataset preparation")

    # Load the monthly demand dataset.
    input_path = settings.gold_data_dir / "monthly_demand.parquet"

    if not input_path.exists():
        raise FileNotFoundError(
            f"Monthly demand dataset not found: {input_path}. "
            "Run build_monthly_demand.py first."
        )

    monthly_demand = pd.read_parquet(input_path)

    LOGGER.info("Loaded monthly demand dataset")
    LOGGER.info("Input rows: %s", len(monthly_demand))
    LOGGER.info(
        "Input products: %s",
        monthly_demand["product_key"].nunique(),
    )

    # Build the complete forecasting dataset.
    builder = ForecastingDatasetBuilder(
        minimum_observed_months=12,
        training_cutoff="2011-07-01",
        incomplete_month_cutoff="2011-12-01",
    )

    forecasting_data = builder.build(monthly_demand)

    # Save the forecasting dataset.
    output_dir = settings.gold_data_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "forecasting_dataset.parquet"

    forecasting_data.to_parquet(
        output_path,
        index=False,
    )

    LOGGER.info("Forecasting dataset created successfully")
    LOGGER.info("Output rows: %s", len(forecasting_data))
    LOGGER.info(
        "Eligible products: %s",
        forecasting_data["product_key"].nunique(),
    )
    LOGGER.info(
        "Date range: %s to %s",
        forecasting_data["month_start"].min(),
        forecasting_data["month_start"].max(),
    )
    LOGGER.info(
        "Observed product-months: %s",
        forecasting_data["is_observed"].sum(),
    )
    LOGGER.info(
        "Zero-demand product-months: %s",
        (~forecasting_data["is_observed"]).sum(),
    )
    LOGGER.info("Output file: %s", output_path)


if __name__ == "__main__":
    main()
