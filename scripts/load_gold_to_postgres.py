"""Load Gold Parquet datasets into the PostgreSQL analytics warehouse."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd
import psycopg
from psycopg import sql

from enterprise_batch_processing.config.settings import settings

LOGGER = logging.getLogger(__name__)

TABLES = (
    "dim_country",
    "dim_customer",
    "dim_date",
    "dim_product",
    "fact_sales",
)


def normalize_value(value: object) -> object:
    """Convert Pandas and NumPy values into PostgreSQL-compatible values."""
    if pd.isna(value):
        return None

    if isinstance(value, pd.Timestamp):
        return value.to_pydatetime()

    if hasattr(value, "item"):
        return value.item()

    return value


def load_table(
    connection: psycopg.Connection[Any],
    table_name: str,
    file_path: Path,
) -> int:
    """Load one Gold Parquet file into its PostgreSQL warehouse table."""
    if not file_path.is_file():
        raise FileNotFoundError(f"Gold file not found: {file_path}")

    dataframe = pd.read_parquet(file_path)

    if dataframe.empty:
        raise ValueError(f"Gold dataset is empty: {file_path}")

    columns = list(dataframe.columns)

    copy_statement = sql.SQL("COPY {} ({}) FROM STDIN").format(
        sql.Identifier("warehouse", table_name),
        sql.SQL(", ").join(map(sql.Identifier, columns)),
    )

    with connection.cursor() as cursor, cursor.copy(copy_statement) as copy:
        for row in dataframe.itertuples(index=False, name=None):
            normalized_row = tuple(normalize_value(value) for value in row)
            copy.write_row(normalized_row)

    LOGGER.info(
        "Loaded %s rows into warehouse.%s",
        len(dataframe),
        table_name,
    )

    return len(dataframe)


def verify_row_count(
    connection: psycopg.Connection[Any],
    table_name: str,
    expected_count: int,
) -> None:
    """Verify PostgreSQL row count against the Gold Parquet row count."""
    with connection.cursor() as cursor:
        cursor.execute(
            sql.SQL("SELECT COUNT(*) FROM {}").format(
                sql.Identifier("warehouse", table_name)
            )
        )
        result = cursor.fetchone()

    if result is None:
        raise RuntimeError(f"Unable to retrieve count for {table_name}")

    actual_count = result[0]

    if not isinstance(actual_count, int):
        raise TypeError(f"Unexpected count type for {table_name}")

    if actual_count != expected_count:
        raise ValueError(
            f"Row count mismatch for {table_name}: "
            f"expected {expected_count}, got {actual_count}"
        )

    LOGGER.info("Validated %s: %s rows", table_name, actual_count)


def main() -> None:
    """Load and validate all Gold warehouse tables."""
    logging.basicConfig(
        level=settings.log_level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    LOGGER.info("Starting Gold-to-PostgreSQL loading process")

    with (
        psycopg.connect(
            host=settings.postgres_host,
            port=settings.postgres_port,
            dbname=settings.postgres_db,
            user=settings.postgres_user,
            password=settings.postgres_password,
        ) as connection,
        connection.transaction(),
    ):
        expected_counts: dict[str, int] = {}

        for table_name in TABLES:
            file_path = settings.gold_data_dir / f"{table_name}.parquet"

            expected_counts[table_name] = load_table(
                connection,
                table_name,
                file_path,
            )

        for table_name, expected_count in expected_counts.items():
            verify_row_count(
                connection,
                table_name,
                expected_count,
            )

    LOGGER.info("All Gold datasets loaded and validated successfully")


if __name__ == "__main__":
    main()
