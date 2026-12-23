"""Unit tests for the Bronze writer."""

from pathlib import Path

import pandas as pd
import pytest

from enterprise_batch_processing.ingestion.bronze_writer import BronzeWriter


def test_write_parquet_successfully(tmp_path: Path) -> None:
    """Verify DataFrame is written and can be read back."""
    dataframe = pd.DataFrame(
        {
            "Invoice": [536365, 536366],
            "Quantity": [6, 10],
            "Price": [2.55, 3.39],
        }
    )

    writer = BronzeWriter(output_dir=tmp_path)
    output_path = writer.write(dataframe, "sales_bronze")

    assert output_path == tmp_path / "sales_bronze.parquet"
    assert output_path.is_file()

    actual_data = pd.read_parquet(output_path, engine="pyarrow")
    pd.testing.assert_frame_equal(actual_data, dataframe)


def test_write_creates_output_directory(tmp_path: Path) -> None:
    """Verify the Bronze directory is created when missing."""
    output_dir = tmp_path / "bronze"

    dataframe = pd.DataFrame({"Invoice": [536365]})
    writer = BronzeWriter(output_dir=output_dir)

    output_path = writer.write(dataframe, "sales_bronze")

    assert output_dir.is_dir()
    assert output_path.is_file()


@pytest.mark.parametrize("dataset_name", ["", "   "])
def test_write_rejects_empty_dataset_name(
    tmp_path: Path,
    dataset_name: str,
) -> None:
    """Verify empty dataset names are rejected."""
    writer = BronzeWriter(output_dir=tmp_path)
    dataframe = pd.DataFrame({"Invoice": [536365]})

    with pytest.raises(ValueError, match="Dataset name cannot be empty"):
        writer.write(dataframe, dataset_name)


@pytest.mark.parametrize(
    "dataset_name",
    ["../sales", "folder/sales", "folder\\sales"],
)
def test_write_rejects_directory_paths(
    tmp_path: Path,
    dataset_name: str,
) -> None:
    """Verify dataset names cannot contain directory paths."""
    writer = BronzeWriter(output_dir=tmp_path)
    dataframe = pd.DataFrame({"Invoice": [536365]})

    with pytest.raises(ValueError, match="must not contain directory paths"):
        writer.write(dataframe, dataset_name)
