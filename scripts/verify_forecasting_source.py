"""Verify PostgreSQL tables required for demand forecasting."""

import logging

import psycopg
from psycopg import sql

from enterprise_batch_processing.config.settings import settings

LOGGER = logging.getLogger(__name__)

TABLES = (
    "fact_sales",
    "dim_product",
    "dim_date",
)


def main() -> None:
    """Check row counts for forecasting source tables."""

    logging.basicConfig(
        level=settings.log_level,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    with (
        psycopg.connect(
            host=settings.postgres_host,
            port=settings.postgres_port,
            dbname=settings.postgres_db,
            user=settings.postgres_user,
            password=settings.postgres_password,
        ) as connection,
        connection.cursor() as cursor,
    ):
        for table_name in TABLES:
            cursor.execute(
                sql.SQL("SELECT COUNT(*) FROM {}").format(
                    sql.Identifier("warehouse", table_name)
                )
            )

            result = cursor.fetchone()

            if result is None:
                raise RuntimeError(f"Unable to retrieve row count for {table_name}")

            LOGGER.info(
                "warehouse.%-15s | %s rows",
                table_name,
                result[0],
            )


if __name__ == "__main__":
    main()
