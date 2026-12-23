"""Investigate negative-quantity transactions without cancellation invoices."""

import logging

import pandas as pd

logger = logging.getLogger(__name__)


class ReturnInvestigator:
    """Analyze negative quantities not associated with C invoices."""

    def investigate(self, dataframe: pd.DataFrame) -> dict[str, object]:
        """Generate diagnostic metrics for possible return transactions."""
        logger.info("Starting return investigation.")

        negative_quantity_mask = dataframe["quantity"] < 0

        cancellation_mask = dataframe["invoice"].str.startswith(
            "C",
            na=False,
        )

        return_dataframe = dataframe[negative_quantity_mask & ~cancellation_mask].copy()

        country_summary = (
            return_dataframe.groupby("country", dropna=False)
            .agg(
                transaction_rows=("invoice", "size"),
                unique_invoices=("invoice", "nunique"),
                negative_quantity=("quantity", "sum"),
            )
            .reset_index()
            .sort_values("transaction_rows", ascending=False)
        )

        sample_records = return_dataframe[
            [
                "invoice",
                "stock_code",
                "description",
                "quantity",
                "invoice_date",
                "price",
                "customer_id",
                "country",
            ]
        ].head(20)

        report: dict[str, object] = {
            "total_return_candidate_rows": len(return_dataframe),
            "unique_invoices": int(return_dataframe["invoice"].nunique()),
            "unique_products": int(return_dataframe["stock_code"].nunique()),
            "unique_customers": int(return_dataframe["customer_id"].nunique()),
            "missing_customer_id_rows": int(
                return_dataframe["customer_id"].isna().sum()
            ),
            "total_negative_quantity": int(return_dataframe["quantity"].sum()),
            "total_transaction_value": float(
                (return_dataframe["quantity"] * return_dataframe["price"]).sum()
            ),
            "zero_price_rows": int((return_dataframe["price"] == 0).sum()),
            "positive_price_rows": int((return_dataframe["price"] > 0).sum()),
            "negative_price_rows": int((return_dataframe["price"] < 0).sum()),
            "minimum_price": (
                float(return_dataframe["price"].min())
                if not return_dataframe.empty
                else 0.0
            ),
            "maximum_price": (
                float(return_dataframe["price"].max())
                if not return_dataframe.empty
                else 0.0
            ),
            "absolute_transaction_value": float(
                (
                    return_dataframe["quantity"].abs() * return_dataframe["price"].abs()
                ).sum()
            ),
            "country_summary": country_summary.to_dict(orient="records"),
            "sample_records": sample_records.to_dict(orient="records"),
        }

        logger.info(
            "Return investigation completed: %d candidate rows.",
            len(return_dataframe),
        )

        return report
