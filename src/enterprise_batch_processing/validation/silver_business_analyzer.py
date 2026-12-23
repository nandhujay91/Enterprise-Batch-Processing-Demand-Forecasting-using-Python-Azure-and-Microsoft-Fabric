"""Business-rule analysis for Silver retail datasets."""

import logging

import pandas as pd

logger = logging.getLogger(__name__)


class SilverBusinessAnalyzer:
    """Analyze retail business patterns without modifying source data."""

    def analyze(self, dataframe: pd.DataFrame) -> dict[str, int]:
        """Generate diagnostic business metrics from a Silver DataFrame."""
        logger.info("Starting Silver business-rule analysis.")

        cancellation_mask = dataframe["invoice"].str.startswith(
            "C",
            na=False,
        )

        negative_quantity_mask = dataframe["quantity"] < 0

        report = {
            "total_rows": len(dataframe),
            "unique_invoices": int(dataframe["invoice"].nunique()),
            "unique_products": int(dataframe["stock_code"].nunique()),
            "duplicate_rows": int(dataframe.duplicated().sum()),
            "cancellation_invoice_rows": int(cancellation_mask.sum()),
            "negative_quantity_rows": int(negative_quantity_mask.sum()),
            "negative_quantity_with_c_invoice": int(
                (negative_quantity_mask & cancellation_mask).sum()
            ),
            "negative_quantity_without_c_invoice": int(
                (negative_quantity_mask & ~cancellation_mask).sum()
            ),
            "negative_price_rows": int((dataframe["price"] < 0).sum()),
            "zero_price_rows": int((dataframe["price"] == 0).sum()),
            "missing_customer_ids": int(dataframe["customer_id"].isna().sum()),
            "missing_descriptions": int(dataframe["description"].isna().sum()),
        }

        logger.info("Silver business-rule analysis completed.")

        return report
