"""Unit tests for the Silver pipeline."""

from pathlib import Path

import pandas as pd
import pytest

from enterprise_batch_processing.transformation.silver_pipeline import SilverPipeline


@pytest.fixture
def sample_bronze_data() -> pd.DataFrame:
    """Create sample Bronze data for testing."""
    return pd.DataFrame(
        {
            "Invoice": ["536365", "536366"],
            "StockCode": ["85123A", "71053"],
            "Description": ["Product A", "Product B"],
            "Quantity": [6, -2],
            "InvoiceDate": [
                "2010-12-01 08:26:00",
                "2010-12-01 08:28:00",
            ],
            "Price": [2.55, 3.39],
            "Customer ID": [17850, None],
            "Country": ["United Kingdom", "France"],
        }
    )


def test_processes_all_bronze_files(
    tmp_path: Path,
    sample_bronze_data: pd.DataFrame,
) -> None:
    """Verify that all Bronze files are processed."""
    bronze_dir = tmp_path / "bronze"
    silver_dir = tmp_path / "silver"
    bronze_dir.mkdir()

    sample_bronze_data.to_parquet(
        bronze_dir / "online_retail_2009_2010.parquet",
        index=False,
    )
    sample_bronze_data.to_parquet(
        bronze_dir / "online_retail_2010_2011.parquet",
        index=False,
    )

    pipeline = SilverPipeline(
        bronze_dir=bronze_dir,
        silver_dir=silver_dir,
    )

    output_paths = pipeline.run()

    assert len(output_paths) == 2
    assert all(path.is_file() for path in output_paths)


def test_preserves_row_counts_and_standardizes_columns(
    tmp_path: Path,
    sample_bronze_data: pd.DataFrame,
) -> None:
    """Verify row counts and standardized column names."""
    bronze_dir = tmp_path / "bronze"
    silver_dir = tmp_path / "silver"
    bronze_dir.mkdir()

    sample_bronze_data.to_parquet(
        bronze_dir / "online_retail.parquet",
        index=False,
    )

    pipeline = SilverPipeline(
        bronze_dir=bronze_dir,
        silver_dir=silver_dir,
    )

    output_paths = pipeline.run()
    result = pd.read_parquet(output_paths[0])

    assert len(result) == len(sample_bronze_data)
    assert result.columns.tolist() == [
        "invoice",
        "stock_code",
        "description",
        "quantity",
        "invoice_date",
        "price",
        "customer_id",
        "country",
    ]


def test_raises_error_when_bronze_directory_is_missing(
    tmp_path: Path,
) -> None:
    """Verify that a missing Bronze directory raises an error."""
    bronze_dir = tmp_path / "missing_bronze"

    pipeline = SilverPipeline(
        bronze_dir=bronze_dir,
        silver_dir=tmp_path / "silver",
    )

    with pytest.raises(FileNotFoundError, match="No Parquet files found"):
        pipeline.run()


def test_raises_error_when_bronze_directory_is_empty(
    tmp_path: Path,
) -> None:
    """Verify that an empty Bronze directory raises an error."""
    bronze_dir = tmp_path / "bronze"
    bronze_dir.mkdir()

    pipeline = SilverPipeline(
        bronze_dir=bronze_dir,
        silver_dir=tmp_path / "silver",
    )

    with pytest.raises(FileNotFoundError, match="No Parquet files found"):
        pipeline.run()


def test_returns_generated_silver_file_paths(
    tmp_path: Path,
    sample_bronze_data: pd.DataFrame,
) -> None:
    """Verify that the pipeline returns Silver output paths."""
    bronze_dir = tmp_path / "bronze"
    silver_dir = tmp_path / "silver"
    bronze_dir.mkdir()

    sample_bronze_data.to_parquet(
        bronze_dir / "online_retail.parquet",
        index=False,
    )

    pipeline = SilverPipeline(
        bronze_dir=bronze_dir,
        silver_dir=silver_dir,
    )

    output_paths = pipeline.run()

    assert output_paths == [silver_dir / "online_retail.parquet"]
