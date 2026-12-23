"""Transform Bronze datasets into standardized Silver datasets."""

import logging

import pandas as pd

logger = logging.getLogger(__name__)


class SilverTransformer:
    """Apply standardization rules to Bronze retail datasets."""

    COLUMN_RENAME_MAP = {
        "Invoice": "invoice",
        "StockCode": "stock_code",
        "Description": "description",
        "Quantity": "quantity",
        "InvoiceDate": "invoice_date",
        "Price": "price",
        "Customer ID": "customer_id",
        "Country": "country",
    }

    def transform(self, dataframe: pd.DataFrame) -> pd.DataFrame:
        """Standardize column names and data types."""
        logger.info("Starting Silver transformation.")

        silver_dataframe = dataframe.copy()

        silver_dataframe.columns = silver_dataframe.columns.str.strip()

        silver_dataframe = silver_dataframe.rename(columns=self.COLUMN_RENAME_MAP)

        silver_dataframe["invoice"] = silver_dataframe["invoice"].astype("string")
        silver_dataframe["stock_code"] = silver_dataframe["stock_code"].astype("string")
        silver_dataframe["description"] = silver_dataframe["description"].astype(
            "string"
        )
        silver_dataframe["quantity"] = pd.to_numeric(
            silver_dataframe["quantity"],
            errors="raise",
        ).astype("Int64")
        silver_dataframe["invoice_date"] = pd.to_datetime(
            silver_dataframe["invoice_date"],
            errors="raise",
        )
        silver_dataframe["price"] = pd.to_numeric(
            silver_dataframe["price"],
            errors="raise",
        ).astype("float64")
        silver_dataframe["customer_id"] = pd.to_numeric(
            silver_dataframe["customer_id"],
            errors="raise",
        ).astype("Int64")
        silver_dataframe["country"] = silver_dataframe["country"].astype("string")

        logger.info(
            "Silver transformation completed: %d rows, %d columns.",
            len(silver_dataframe),
            len(silver_dataframe.columns),
        )

        return silver_dataframe
