"""Validation utilities for Silver layer datasets."""

import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)


class SilverValidator:
    """Validate standardized Silver datasets."""

    REQUIRED_COLUMNS = {
        "invoice",
        "stock_code",
        "description",
        "quantity",
        "invoice_date",
        "price",
        "customer_id",
        "country",
    }

    EXPECTED_DTYPES = {
        "invoice": "string",
        "stock_code": "string",
        "description": "string",
        "quantity": "Int64",
        "price": "float64",
        "customer_id": "Int64",
        "country": "string",
    }

    def validate(self, file_path: Path) -> dict[str, object]:
        """Validate a Silver Parquet file and return quality metrics."""
        if not file_path.is_file():
            raise FileNotFoundError(f"Silver file not found: {file_path}")

        logger.info("Starting Silver validation: %s", file_path.name)

        dataframe = pd.read_parquet(file_path, engine="pyarrow")

        missing_columns = self.REQUIRED_COLUMNS - set(dataframe.columns)

        if missing_columns:
            raise ValueError(
                f"Required columns missing from {file_path.name}: "
                f"{sorted(missing_columns)}"
            )

        dtype_mismatches: dict[str, dict[str, str]] = {}

        for column, expected_dtype in self.EXPECTED_DTYPES.items():
            actual_dtype = dataframe[column].dtype

            is_valid = str(actual_dtype) == expected_dtype

            if not is_valid:
                dtype_mismatches[column] = {
                    "expected": expected_dtype,
                    "actual": str(actual_dtype),
                }

        # Validate datetime independently of timestamp precision.
        invoice_date_dtype = dataframe["invoice_date"].dtype

        if not pd.api.types.is_datetime64_any_dtype(invoice_date_dtype):
            dtype_mismatches["invoice_date"] = {
                "expected": "datetime",
                "actual": str(invoice_date_dtype),
            }

        report: dict[str, object] = {
            "file_name": file_path.name,
            "row_count": len(dataframe),
            "column_count": len(dataframe.columns),
            "missing_values": dataframe.isna().sum().to_dict(),
            "duplicate_rows": int(dataframe.duplicated().sum()),
            "missing_invoice_rows": int(dataframe["invoice"].isna().sum()),
            "missing_stock_code_rows": int(dataframe["stock_code"].isna().sum()),
            "missing_invoice_date_rows": int(dataframe["invoice_date"].isna().sum()),
            "missing_customer_id_rows": int(dataframe["customer_id"].isna().sum()),
            "negative_quantity_rows": int((dataframe["quantity"] < 0).sum()),
            "zero_quantity_rows": int((dataframe["quantity"] == 0).sum()),
            "negative_price_rows": int((dataframe["price"] < 0).sum()),
            "zero_price_rows": int((dataframe["price"] == 0).sum()),
            "dtype_mismatches": dtype_mismatches,
        }

        logger.info(
            "Silver validation completed: %s | Rows: %d | Duplicates: %d",
            file_path.name,
            len(dataframe),
            report["duplicate_rows"],
        )

        return report
