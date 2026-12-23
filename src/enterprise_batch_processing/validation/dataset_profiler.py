"""Dataset profiling utilities for the Online Retail II data source.

This module provides reusable functionality to inspect dataset structure,
schema, completeness, duplicate records, date ranges, and numeric quality.

The profiling process is read-only. It does not modify the source dataset.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)


class DatasetProfiler:
    """Profile Excel datasets and generate structured quality metrics."""

    def __init__(self, dataset_path: Path) -> None:
        """Initialize the profiler with the source dataset path."""
        self.dataset_path = dataset_path

        if not self.dataset_path.exists():
            raise FileNotFoundError(f"Dataset file does not exist: {self.dataset_path}")

        if self.dataset_path.suffix.lower() not in {".xlsx", ".xls"}:
            raise ValueError(f"Unsupported file format: {self.dataset_path.suffix}")

    def profile(self) -> dict[str, Any]:
        """Profile all worksheets and return a consolidated report."""
        logger.info("Starting dataset profiling: %s", self.dataset_path)

        report: dict[str, Any] = {
            "dataset_name": self.dataset_path.name,
            "sheet_count": 0,
            "sheets": {},
        }

        with pd.ExcelFile(self.dataset_path) as excel_file:
            report["sheet_count"] = len(excel_file.sheet_names)

            for sheet_name in excel_file.sheet_names:
                logger.info("Profiling worksheet: %s", sheet_name)

                dataframe = pd.read_excel(
                    excel_file,
                    sheet_name=sheet_name,
                )

                report["sheets"][sheet_name] = self._profile_dataframe(dataframe)

        logger.info("Dataset profiling completed successfully.")
        return report

    def _profile_dataframe(self, dataframe: pd.DataFrame) -> dict[str, Any]:
        """Generate profiling metrics for an individual worksheet."""
        row_count = len(dataframe)

        return {
            "row_count": row_count,
            "column_count": len(dataframe.columns),
            "columns": self._get_column_metadata(dataframe),
            "missing_values": self._get_missing_value_metrics(dataframe),
            "duplicate_rows": int(dataframe.duplicated().sum()),
            "date_ranges": self._get_date_ranges(dataframe),
            "numeric_quality": self._get_numeric_quality(dataframe),
        }

    @staticmethod
    def _get_column_metadata(dataframe: pd.DataFrame) -> dict[str, str]:
        """Return the column names and their detected data types."""
        return {str(column): str(dtype) for column, dtype in dataframe.dtypes.items()}

    @staticmethod
    def _get_missing_value_metrics(
        dataframe: pd.DataFrame,
    ) -> dict[str, dict[str, float | int]]:
        """Calculate missing-value counts and percentages by column."""
        missing_counts = dataframe.isna().sum()
        row_count = len(dataframe)

        return {
            str(column): {
                "count": int(count),
                "percentage": round(float(count / row_count * 100), 2)
                if row_count
                else 0.0,
            }
            for column, count in missing_counts.items()
            if count > 0
        }

    @staticmethod
    def _get_date_ranges(
        dataframe: pd.DataFrame,
    ) -> dict[str, dict[str, str | int]]:
        """Identify date columns and calculate their valid date ranges."""
        date_metrics: dict[str, dict[str, str | int]] = {}

        for column in dataframe.columns:
            if "date" not in str(column).lower():
                continue

            dates = pd.to_datetime(dataframe[column], errors="coerce")
            valid_dates = dates.dropna()

            if valid_dates.empty:
                continue

            date_metrics[str(column)] = {
                "minimum": str(valid_dates.min()),
                "maximum": str(valid_dates.max()),
                "invalid_or_missing": int(dates.isna().sum()),
            }

        return date_metrics

    @staticmethod
    def _get_numeric_quality(
        dataframe: pd.DataFrame,
    ) -> dict[str, dict[str, float | int]]:
        """Calculate basic quality metrics for relevant numeric columns."""
        numeric_metrics: dict[str, dict[str, float | int]] = {}

        for column in ("Quantity", "Price"):
            if column not in dataframe.columns:
                continue

            values = pd.to_numeric(dataframe[column], errors="coerce")
            valid_values = values.dropna()

            if valid_values.empty:
                continue

            numeric_metrics[column] = {
                "minimum": float(valid_values.min()),
                "maximum": float(valid_values.max()),
                "negative_count": int((valid_values < 0).sum()),
                "zero_count": int((valid_values == 0).sum()),
            }

        return numeric_metrics
