"""Execute data-quality validation for all Bronze datasets."""

import json
import logging

from enterprise_batch_processing.config.settings import settings
from enterprise_batch_processing.validation.bronze_validator import BronzeValidator


def main() -> None:
    """Validate all Parquet datasets in the Bronze layer."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    validator = BronzeValidator()

    bronze_files = sorted(settings.bronze_data_dir.glob("*.parquet"))

    if not bronze_files:
        raise FileNotFoundError("No Parquet files found in the Bronze layer.")

    validation_reports = []

    for file_path in bronze_files:
        report = validator.validate(file_path)
        validation_reports.append(report)

    settings.reports_dir.mkdir(parents=True, exist_ok=True)

    report_path = settings.reports_dir / "bronze_validation_report.json"

    with report_path.open("w", encoding="utf-8") as file:
        json.dump(validation_reports, file, indent=4, default=str)

    print("\nBronze validation completed.")

    for report in validation_reports:
        print(f"\nDataset: {report['file_name']}")
        print(f"Rows: {report['row_count']:,}")
        print(f"Duplicates: {report['duplicate_rows']:,}")
        print(f"Negative quantities: {report['negative_quantity_rows']:,}")
        print(f"Zero quantities: {report['zero_quantity_rows']:,}")
        print(f"Negative prices: {report['negative_price_rows']:,}")
        print(f"Zero prices: {report['zero_price_rows']:,}")
        print(f"Invalid invoice dates: {report['invalid_invoice_dates']:,}")

    print(f"\nValidation report saved to: {report_path}")


if __name__ == "__main__":
    main()
