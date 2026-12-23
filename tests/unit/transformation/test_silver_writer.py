"""Unit tests for the Silver writer."""

import pandas as pd
import pytest

from enterprise_batch_processing.transformation.silver_writer import SilverWriter


@pytest.fixture
def sample_silver_data() -> pd.DataFrame:
    """Create sample Silver data for testing."""
    return pd.DataFrame(
        {
            "invoice": pd.Series(["536365", "536366"], dtype="string"),
            "stock_code": pd.Series(["85123A", "71053"], dtype="string"),
            "quantity": pd.Series([6, -2], dtype="Int64"),
            "price": [2.55, 3.39],
        }
    )


def test_writes_silver_parquet_successfully(
    tmp_path: pytest.TempPathFactory,
    sample_silver_data: pd.DataFrame,
) -> None:
    """Verify that Silver data is written as a Parquet file."""
    writer = SilverWriter(output_dir=tmp_path)
    output_path = writer.write(sample_silver_data, "test_silver")

    assert output_path.is_file()
    assert output_path.name == "test_silver.parquet"

    saved_dataframe = pd.read_parquet(output_path)

    pd.testing.assert_frame_equal(saved_dataframe, sample_silver_data)


def test_creates_output_directory(
    tmp_path: pytest.TempPathFactory,
    sample_silver_data: pd.DataFrame,
) -> None:
    """Verify that the output directory is created automatically."""
    output_dir = tmp_path / "silver_output"
    writer = SilverWriter(output_dir=output_dir)

    writer.write(sample_silver_data, "test_silver")

    assert output_dir.is_dir()


@pytest.mark.parametrize("dataset_name", ["", "   "])
def test_rejects_empty_dataset_name(
    tmp_path: pytest.TempPathFactory,
    sample_silver_data: pd.DataFrame,
    dataset_name: str,
) -> None:
    """Verify that empty dataset names are rejected."""
    writer = SilverWriter(output_dir=tmp_path)

    with pytest.raises(ValueError, match="Dataset name cannot be empty"):
        writer.write(sample_silver_data, dataset_name)


@pytest.mark.parametrize(
    "dataset_name",
    ["../sales", "folder/sales", "folder\\sales"],
)
def test_rejects_directory_paths_in_dataset_name(
    tmp_path: pytest.TempPathFactory,
    sample_silver_data: pd.DataFrame,
    dataset_name: str,
) -> None:
    """Verify that directory paths are rejected."""
    writer = SilverWriter(output_dir=tmp_path)

    with pytest.raises(ValueError, match="must not contain directory paths"):
        writer.write(sample_silver_data, dataset_name)
