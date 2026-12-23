"""Execute data-quality validation for all Silver datasets."""

import json
import logging

from enterprise_batch_processing.config.settings import settings
from enterprise_batch_processing.validation.silver_validator import SilverValidator


def main() -> None:
    """Validate all Parquet datasets in the Silver layer."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    validator = SilverValidator()

    silver_files = sorted(settings.silver_data_dir.glob("*.parquet"))

    if not silver_files:
        raise FileNotFoundError("No Parquet files found in the Silver layer.")

    validation_reports = []

    for file_path in silver_files:
        report = validator.validate(file_path)
        validation_reports.append(report)

    settings.reports_dir.mkdir(parents=True, exist_ok=True)

    report_path = settings.reports_dir / "silver_validation_report.json"

    with report_path.open("w", encoding="utf-8") as file:
        json.dump(validation_reports, file, indent=4, default=str)

    print("\nSilver validation completed.")

    for report in validation_reports:
        print(f"\nDataset: {report['file_name']}")
        print(f"Rows: {report['row_count']:,}")
        print(f"Columns: {report['column_count']}")
        print(f"Duplicates: {report['duplicate_rows']:,}")
        print(f"Missing invoice IDs: {report['missing_invoice_rows']:,}")
        print(f"Missing stock codes: {report['missing_stock_code_rows']:,}")
        print(f"Missing invoice dates: {report['missing_invoice_date_rows']:,}")
        print(f"Missing customer IDs: {report['missing_customer_id_rows']:,}")
        print(f"Negative quantities: {report['negative_quantity_rows']:,}")
        print(f"Zero quantities: {report['zero_quantity_rows']:,}")
        print(f"Negative prices: {report['negative_price_rows']:,}")
        print(f"Zero prices: {report['zero_price_rows']:,}")
        print(f"Dtype mismatches: {report['dtype_mismatches']}")

    print(f"\nValidation report saved to: {report_path}")


if __name__ == "__main__":
    main()
