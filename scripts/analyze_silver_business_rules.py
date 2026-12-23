"""Analyze business patterns in all Silver retail datasets."""

import json
import logging

import pandas as pd

from enterprise_batch_processing.config.settings import settings
from enterprise_batch_processing.validation.silver_business_analyzer import (
    SilverBusinessAnalyzer,
)


def main() -> None:
    """Analyze Silver datasets and save business-rule metrics."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    analyzer = SilverBusinessAnalyzer()

    silver_files = sorted(settings.silver_data_dir.glob("*.parquet"))

    if not silver_files:
        raise FileNotFoundError("No Parquet files found in the Silver layer.")

    analysis_reports = []

    for file_path in silver_files:
        logging.info("Analyzing Silver dataset: %s", file_path.name)

        dataframe = pd.read_parquet(file_path, engine="pyarrow")

        report = analyzer.analyze(dataframe)
        report["file_name"] = file_path.name

        analysis_reports.append(report)

    settings.reports_dir.mkdir(parents=True, exist_ok=True)

    report_path = settings.reports_dir / "silver_business_analysis.json"

    with report_path.open("w", encoding="utf-8") as file:
        json.dump(analysis_reports, file, indent=4, default=str)

    print("\nSilver business-rule analysis completed.")

    for report in analysis_reports:
        print(f"\nDataset: {report['file_name']}")
        print(f"Total rows: {report['total_rows']:,}")
        print(f"Unique invoices: {report['unique_invoices']:,}")
        print(f"Unique products: {report['unique_products']:,}")
        print(f"Duplicate rows: {report['duplicate_rows']:,}")
        print(f"Cancellation invoice rows: {report['cancellation_invoice_rows']:,}")
        print(f"Negative quantity rows: {report['negative_quantity_rows']:,}")
        print(
            "Negative quantity with C invoice: "
            f"{report['negative_quantity_with_c_invoice']:,}"
        )
        print(
            "Negative quantity without C invoice: "
            f"{report['negative_quantity_without_c_invoice']:,}"
        )
        print(f"Negative price rows: {report['negative_price_rows']:,}")
        print(f"Zero price rows: {report['zero_price_rows']:,}")
        print(f"Missing customer IDs: {report['missing_customer_ids']:,}")
        print(f"Missing descriptions: {report['missing_descriptions']:,}")

    print(f"\nAnalysis report saved to: {report_path}")


if __name__ == "__main__":
    main()
