"""Build the monthly product demand dataset from PostgreSQL."""

import logging

import pandas as pd
from sqlalchemy import create_engine
from sqlalchemy.engine import URL

from enterprise_batch_processing.config.settings import settings
from enterprise_batch_processing.features.monthly_demand import (
    MonthlyDemandBuilder,
)

LOGGER = logging.getLogger(__name__)


def load_warehouse_data() -> dict[str, pd.DataFrame]:
    """Extract the required Gold warehouse tables from PostgreSQL."""

    queries = {
        "fact_sales": """
            SELECT
                product_key,
                date_key,
                invoice,
                quantity,
                transaction_type
            FROM warehouse.fact_sales
        """,
        "dim_product": """
            SELECT
                product_key,
                stock_code,
                description
            FROM warehouse.dim_product
        """,
        "dim_date": """
            SELECT
                date_key,
                year,
                month
            FROM warehouse.dim_date
        """,
    }

    database_url = URL.create(
        drivername="postgresql+psycopg",
        username=settings.postgres_user,
        password=settings.postgres_password,
        host=settings.postgres_host,
        port=settings.postgres_port,
        database=settings.postgres_db,
    )

    datasets: dict[str, pd.DataFrame] = {}

    engine = create_engine(database_url)

    try:
        with engine.connect() as connection:
            for name, query in queries.items():
                datasets[name] = pd.read_sql_query(
                    query,
                    connection,
                )

                LOGGER.info(
                    "Extracted %s rows from %s",
                    len(datasets[name]),
                    name,
                )
    finally:
        engine.dispose()

    return datasets


def main() -> None:
    """Extract warehouse data and generate monthly demand features."""

    logging.basicConfig(
        level=settings.log_level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    LOGGER.info("Starting monthly demand feature engineering")

    datasets = load_warehouse_data()

    builder = MonthlyDemandBuilder()

    monthly_demand = builder.build(
        fact_sales=datasets["fact_sales"],
        dim_product=datasets["dim_product"],
        dim_date=datasets["dim_date"],
    )

    output_dir = settings.gold_data_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "monthly_demand.parquet"

    monthly_demand.to_parquet(
        output_path,
        index=False,
    )

    LOGGER.info("Monthly demand dataset created")
    LOGGER.info("Output rows: %s", len(monthly_demand))
    LOGGER.info("Unique products: %s", monthly_demand["product_key"].nunique())
    LOGGER.info(
        "Date range: %s to %s",
        monthly_demand["month_start"].min(),
        monthly_demand["month_start"].max(),
    )
    LOGGER.info("Output file: %s", output_path)


if __name__ == "__main__":
    main()
