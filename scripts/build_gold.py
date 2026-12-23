"""Execute the Gold warehouse pipeline using Silver Parquet datasets."""

import logging
from pathlib import Path

import pandas as pd

from enterprise_batch_processing.transformation.source_overlap_reconciler import (
    SourceOverlapReconciler,
)
from enterprise_batch_processing.warehouse.gold_pipeline import (
    GoldWarehousePipeline,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SILVER_DIR = PROJECT_ROOT / "data" / "silver"
GOLD_DIR = PROJECT_ROOT / "data" / "gold"

SILVER_FILES = [
    SILVER_DIR / "online_retail_2009_2010.parquet",
    SILVER_DIR / "online_retail_2010_2011.parquet",
]


def main() -> None:
    """Build and save the Gold warehouse tables."""

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    logger = logging.getLogger(__name__)

    # Check that all Silver input files exist.
    for file_path in SILVER_FILES:
        if not file_path.is_file():
            raise FileNotFoundError(f"Silver dataset not found: {file_path}")

    # Read Silver datasets.
    logger.info("Reading Silver Parquet datasets.")

    primary = pd.read_parquet(SILVER_FILES[0])
    secondary = pd.read_parquet(SILVER_FILES[1])

    logger.info("Primary Silver rows: %s", len(primary))
    logger.info("Secondary Silver rows: %s", len(secondary))

    # Reconcile overlapping records across source datasets.
    logger.info("Reconciling overlapping Silver records.")

    reconciler = SourceOverlapReconciler()

    transactions = reconciler.reconcile(
        primary=primary,
        secondary=secondary,
    )

    logger.info("Reconciled transaction rows: %s", len(transactions))
    logger.info(
        "Rows removed during reconciliation: %s",
        len(primary) + len(secondary) - len(transactions),
    )

    # Build Gold dimensions and fact table.
    logger.info("Building Gold warehouse tables.")

    pipeline = GoldWarehousePipeline()
    gold_tables = pipeline.build(transactions)

    # Create the Gold output directory.
    GOLD_DIR.mkdir(parents=True, exist_ok=True)

    # Save Gold tables as Parquet.
    for table_name, dataframe in gold_tables.items():
        output_path = GOLD_DIR / f"{table_name}.parquet"

        dataframe.to_parquet(
            output_path,
            index=False,
        )

        logger.info(
            "Saved %s: %s rows -> %s",
            table_name,
            len(dataframe),
            output_path,
        )

    # Report final fact table quality metrics.
    fact_sales = gold_tables["fact_sales"]

    logger.info("Gold warehouse build completed.")
    logger.info("Fact sales rows: %s", len(fact_sales))
    logger.info(
        "Unknown product mappings: %s",
        int((fact_sales["product_key"] == 0).sum()),
    )
    logger.info(
        "Unknown customer mappings: %s",
        int((fact_sales["customer_key"] == 0).sum()),
    )
    logger.info(
        "Unknown date mappings: %s",
        int((fact_sales["date_key"] == 0).sum()),
    )
    logger.info(
        "Unknown country mappings: %s",
        int((fact_sales["country_key"] == 0).sum()),
    )


if __name__ == "__main__":
    main()
