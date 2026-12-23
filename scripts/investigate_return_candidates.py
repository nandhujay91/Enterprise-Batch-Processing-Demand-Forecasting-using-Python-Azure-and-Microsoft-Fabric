"""Investigate possible return transactions in Silver datasets."""

import json
import logging
from typing import cast

import pandas as pd

from enterprise_batch_processing.config.settings import settings
from enterprise_batch_processing.validation.return_investigator import (
    ReturnInvestigator,
)

logger = logging.getLogger(__name__)


def main() -> None:
    """Investigate negative-quantity transactions without C invoices."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    investigator = ReturnInvestigator()

    silver_files = sorted(settings.silver_data_dir.glob("*.parquet"))

    if not silver_files:
        raise FileNotFoundError("No Parquet files found in the Silver layer.")

    investigation_reports: list[dict[str, object]] = []

    for file_path in silver_files:
        logger.info("Investigating dataset: %s", file_path.name)

        dataframe = pd.read_parquet(file_path, engine="pyarrow")

        report = investigator.investigate(dataframe)
        report["file_name"] = file_path.name

        investigation_reports.append(report)

    settings.reports_dir.mkdir(parents=True, exist_ok=True)

    report_path = settings.reports_dir / "return_investigation.json"

    with report_path.open("w", encoding="utf-8") as file:
        json.dump(investigation_reports, file, indent=4, default=str)

    print("\nReturn candidate investigation completed.")

    for report in investigation_reports:
        print(f"\nDataset: {report['file_name']}")
        print(f"Return candidate rows: {report['total_return_candidate_rows']:,}")
        print(f"Unique invoices: {report['unique_invoices']:,}")
        print(f"Unique products: {report['unique_products']:,}")
        print(f"Unique customers: {report['unique_customers']:,}")
        print(f"Missing customer IDs: {report['missing_customer_id_rows']:,}")
        print(f"Total negative quantity: {report['total_negative_quantity']:,}")
        print(f"Net transaction value: {report['total_transaction_value']:,.2f}")

        print("\nPrice analysis:")
        print(f"Zero-price rows: {report['zero_price_rows']:,}")
        print(f"Positive-price rows: {report['positive_price_rows']:,}")
        print(f"Negative-price rows: {report['negative_price_rows']:,}")
        print(f"Minimum price: {report['minimum_price']:.2f}")
        print(f"Maximum price: {report['maximum_price']:.2f}")
        print(
            f"Absolute transaction value: {report['absolute_transaction_value']:,.2f}"
        )

        print("\nCountry summary:")

        country_summary = cast(
            list[dict[str, object]],
            report["country_summary"],
        )

        for country in country_summary:
            print(
                f"  {country['country']}: "
                f"{country['transaction_rows']:,} rows | "
                f"{country['unique_invoices']:,} invoices"
            )

        print("\nSample records:")

        sample_records = cast(
            list[dict[str, object]],
            report["sample_records"],
        )

        for record in sample_records[:5]:
            print(
                f"  Invoice: {record['invoice']} | "
                f"Product: {record['stock_code']} | "
                f"Quantity: {record['quantity']} | "
                f"Price: {record['price']} | "
                f"Customer: {record['customer_id']} | "
                f"Country: {record['country']}"
            )

    print(f"\nInvestigation report saved to: {report_path}")


if __name__ == "__main__":
    main()
