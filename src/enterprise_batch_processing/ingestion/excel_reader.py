"""Excel source reader for batch ingestion."""

from pathlib import Path

import pandas as pd

from enterprise_batch_processing.config.settings import settings


class ExcelReader:
    """Read source worksheets from Excel workbooks."""

    def __init__(self, file_path: Path | None = None) -> None:
        self.file_path = (
            file_path
            if file_path is not None
            else settings.raw_data_dir / "online_retail_II.xlsx"
        )

    def read_sheet(self, sheet_name: str) -> pd.DataFrame:
        """Read a worksheet and return its contents as a DataFrame."""
        if not self.file_path.is_file():
            raise FileNotFoundError(f"Source Excel file not found: {self.file_path}")

        try:
            dataframe = pd.read_excel(
                self.file_path,
                sheet_name=sheet_name,
                engine="openpyxl",
                dtype={
                    "Invoice": "string",
                    "StockCode": "string",
                    "Description": "string",
                },
            )
        except ValueError as exc:
            raise ValueError(
                f"Worksheet '{sheet_name}' not found in {self.file_path.name}"
            ) from exc

        return dataframe
