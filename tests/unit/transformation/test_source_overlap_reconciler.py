"""Unit tests for source overlap reconciliation."""

import pandas as pd
import pytest

from enterprise_batch_processing.transformation.source_overlap_reconciler import (
    SourceOverlapReconciler,
)


@pytest.fixture
def sample_primary() -> pd.DataFrame:
    """Create a sample primary dataset."""

    return pd.DataFrame(
        {
            "invoice": ["1001", "1001", "1002"],
            "stock_code": ["A", "A", "B"],
            "quantity": [2, 2, 5],
            "price": [10.0, 10.0, 20.0],
        }
    )


@pytest.fixture
def sample_secondary() -> pd.DataFrame:
    """Create a secondary dataset with overlapping records."""

    return pd.DataFrame(
        {
            "invoice": ["1001", "1002", "1003"],
            "stock_code": ["A", "B", "C"],
            "quantity": [2, 5, 3],
            "price": [10.0, 20.0, 15.0],
        }
    )


def test_reconcile_removes_cross_source_overlaps(
    sample_primary: pd.DataFrame,
    sample_secondary: pd.DataFrame,
) -> None:
    """Remove matching occurrences found in both datasets."""

    result = SourceOverlapReconciler().reconcile(
        sample_primary,
        sample_secondary,
    )

    assert len(result) == 4
    assert result["invoice"].tolist() == [
        "1001",
        "1001",
        "1002",
        "1003",
    ]


def test_reconcile_preserves_repeated_rows_within_primary() -> None:
    """Keep legitimate repeated records in the primary dataset."""

    primary = pd.DataFrame(
        {
            "invoice": ["1001", "1001"],
            "stock_code": ["A", "A"],
            "quantity": [2, 2],
        }
    )

    secondary = pd.DataFrame(
        {
            "invoice": ["1001"],
            "stock_code": ["A"],
            "quantity": [2],
        }
    )

    result = SourceOverlapReconciler().reconcile(primary, secondary)

    assert len(result) == 2


def test_reconcile_preserves_additional_secondary_occurrences() -> None:
    """Keep secondary repetitions beyond the primary occurrence count."""

    primary = pd.DataFrame(
        {
            "invoice": ["1001"],
            "stock_code": ["A"],
            "quantity": [2],
        }
    )

    secondary = pd.DataFrame(
        {
            "invoice": ["1001", "1001", "1001"],
            "stock_code": ["A", "A", "A"],
            "quantity": [2, 2, 2],
        }
    )

    result = SourceOverlapReconciler().reconcile(primary, secondary)

    assert len(result) == 3


def test_reconcile_preserves_different_transactions() -> None:
    """Keep records that differ in at least one column."""

    primary = pd.DataFrame(
        {
            "invoice": ["1001"],
            "stock_code": ["A"],
            "quantity": [2],
        }
    )

    secondary = pd.DataFrame(
        {
            "invoice": ["1001"],
            "stock_code": ["A"],
            "quantity": [3],
        }
    )

    result = SourceOverlapReconciler().reconcile(primary, secondary)

    assert len(result) == 2


def test_reconcile_handles_empty_primary_dataset() -> None:
    """Return secondary data when primary is empty."""

    primary = pd.DataFrame(
        {
            "invoice": pd.Series(dtype="string"),
            "quantity": pd.Series(dtype="int64"),
        }
    )

    secondary = pd.DataFrame(
        {
            "invoice": ["1001"],
            "quantity": [2],
        }
    )

    result = SourceOverlapReconciler().reconcile(primary, secondary)

    pd.testing.assert_frame_equal(
        result,
        secondary.reset_index(drop=True),
    )


def test_reconcile_handles_empty_secondary_dataset() -> None:
    """Return primary data when secondary is empty."""

    primary = pd.DataFrame(
        {
            "invoice": ["1001"],
            "quantity": [2],
        }
    )

    secondary = pd.DataFrame(
        {
            "invoice": pd.Series(dtype="string"),
            "quantity": pd.Series(dtype="int64"),
        }
    )

    result = SourceOverlapReconciler().reconcile(primary, secondary)

    pd.testing.assert_frame_equal(
        result,
        primary.reset_index(drop=True),
    )


def test_reconcile_rejects_different_columns() -> None:
    """Reject datasets with incompatible schemas."""

    primary = pd.DataFrame({"invoice": ["1001"]})
    secondary = pd.DataFrame({"stock_code": ["A"]})

    with pytest.raises(ValueError, match="identical columns"):
        SourceOverlapReconciler().reconcile(primary, secondary)


def test_reconcile_handles_missing_values() -> None:
    """Verify that matching records with missing values are reconciled."""

    primary = pd.DataFrame(
        {
            "invoice": ["1001", "1001"],
            "customer_id": pd.Series([pd.NA, pd.NA], dtype="Int64"),
            "quantity": [2, 2],
        }
    )

    secondary = pd.DataFrame(
        {
            "invoice": ["1001", "1001", "1002"],
            "customer_id": pd.Series(
                [pd.NA, pd.NA, 2001],
                dtype="Int64",
            ),
            "quantity": [2, 2, 5],
        }
    )

    result = SourceOverlapReconciler().reconcile(primary, secondary)

    assert len(result) == 3
    assert result["invoice"].tolist() == ["1001", "1001", "1002"]
    assert result["customer_id"].isna().sum() == 2
