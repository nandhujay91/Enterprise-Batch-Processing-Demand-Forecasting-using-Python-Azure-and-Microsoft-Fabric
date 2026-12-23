"""Validation utilities for Bronze layer datasets."""

import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)


class BronzeValidator:
    """Validate the structure and quality of Bronze datasets."""

    REQUIRED_COLUMNS = {
        "Invoice",
        "StockCode",
        "Description",
        "Quantity",
        "InvoiceDate",
        "Price",
        "Customer ID",
        "Country",
    }

    def validate(self, file_path: Path) -> dict[str, object]:
        """Validate a Bronze Parquet file and return quality metrics."""
        if not file_path.is_file():
            raise FileNotFoundError(f"Bronze file not found: {file_path}")

        logger.info("Starting Bronze validation: %s", file_path.name)

        dataframe = pd.read_parquet(file_path, engine="pyarrow")

        missing_columns = self.REQUIRED_COLUMNS - set(dataframe.columns)

        if missing_columns:
            raise ValueError(
                f"Required columns missing from {file_path.name}: "
                f"{sorted(missing_columns)}"
            )

        report: dict[str, object] = {
            "file_name": file_path.name,
            "row_count": len(dataframe),
            "column_count": len(dataframe.columns),
            "missing_values": dataframe.isna().sum().to_dict(),
            "duplicate_rows": int(dataframe.duplicated().sum()),
            "negative_quantity_rows": int((dataframe["Quantity"] < 0).sum()),
            "zero_quantity_rows": int((dataframe["Quantity"] == 0).sum()),
            "negative_price_rows": int((dataframe["Price"] < 0).sum()),
            "zero_price_rows": int((dataframe["Price"] == 0).sum()),
            "invalid_invoice_dates": int(
                pd.to_datetime(dataframe["InvoiceDate"], errors="coerce").isna().sum()
            ),
        }

        logger.info(
            "Bronze validation completed: %s | Rows: %d | Duplicates: %d",
            file_path.name,
            len(dataframe),
            report["duplicate_rows"],
        )

        return report
