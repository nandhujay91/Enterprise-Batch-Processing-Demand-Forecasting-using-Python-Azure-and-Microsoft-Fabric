"""Command-line entry point for the Online Retail II dataset profiler."""

import json
import logging
import sys
from pathlib import Path
from typing import Any

from enterprise_batch_processing.validation.dataset_profiler import (
    DatasetProfiler,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_PATH = PROJECT_ROOT / "data" / "raw" / "online_retail_II.xlsx"

REPORT_PATH = PROJECT_ROOT / "reports" / "dataset_profile.json"


logger = logging.getLogger(__name__)


def configure_logging() -> None:
    """Configure application-wide logging."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
        force=True,
    )


def save_profile_report(report: dict[str, Any]) -> None:
    """Persist the profiling report as a JSON file."""
    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with REPORT_PATH.open("w", encoding="utf-8") as report_file:
        json.dump(
            report,
            report_file,
            indent=4,
            ensure_ascii=False,
        )

    logger.info("Profiling report saved to: %s", REPORT_PATH)


def display_profile_summary(report: dict[str, Any]) -> None:
    """Display a concise summary of the profiling results."""
    print("\n" + "=" * 60)
    print("DATASET PROFILING SUMMARY")
    print("=" * 60)

    print(f"Dataset: {report['dataset_name']}")
    print(f"Worksheets profiled: {report['sheet_count']}")

    total_rows = 0
    total_duplicates = 0

    for sheet_name, metrics in report["sheets"].items():
        row_count = metrics["row_count"]
        duplicate_count = metrics["duplicate_rows"]

        total_rows += row_count
        total_duplicates += duplicate_count

        print(f"\nWorksheet: {sheet_name}")
        print(f"Rows: {row_count:,}")
        print(f"Columns: {metrics['column_count']}")
        print(f"Duplicate rows: {duplicate_count:,}")

    print("\n" + "-" * 60)
    print(f"Total rows: {total_rows:,}")
    print(f"Total duplicate rows: {total_duplicates:,}")
    print("=" * 60)


def main() -> None:
    """Run the dataset profiling workflow."""
    configure_logging()

    try:
        logger.info("Starting dataset profiling workflow.")

        profiler = DatasetProfiler(
            dataset_path=DATASET_PATH,
        )

        report = profiler.profile()

        save_profile_report(report)
        display_profile_summary(report)

        logger.info("Dataset profiling workflow completed successfully.")

    except (FileNotFoundError, ValueError, OSError) as exc:
        logger.exception("Dataset profiling failed: %s", exc)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
