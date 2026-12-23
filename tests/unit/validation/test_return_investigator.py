"""Unit tests for return investigation."""

import pandas as pd

from enterprise_batch_processing.validation.return_investigator import (
    ReturnInvestigator,
)


def create_test_dataframe() -> pd.DataFrame:
    """Create sample retail transactions for testing."""
    return pd.DataFrame(
        {
            "invoice": pd.Series(
                ["536365", "C536366", "536367", "536368"],
                dtype="string",
            ),
            "stock_code": pd.Series(
                ["85123A", "71053", "84406B", "71053"],
                dtype="string",
            ),
            "description": pd.Series(
                ["Product A", "Product B", "Product C", "Product D"],
                dtype="string",
            ),
            "quantity": pd.Series([6, -2, -3, 8], dtype="Int64"),
            "invoice_date": pd.to_datetime(
                [
                    "2010-12-01",
                    "2010-12-01",
                    "2010-12-02",
                    "2010-12-02",
                ]
            ),
            "price": [2.55, 1.50, 2.75, 3.00],
            "customer_id": pd.Series(
                [17850, 13047, 13047, None],
                dtype="Int64",
            ),
            "country": pd.Series(
                [
                    "United Kingdom",
                    "France",
                    "Germany",
                    "Germany",
                ],
                dtype="string",
            ),
        }
    )


def test_investigates_negative_quantities_without_c_invoice() -> None:
    """Verify only negative quantities without C invoices are selected."""
    investigator = ReturnInvestigator()
    dataframe = create_test_dataframe()

    report = investigator.investigate(dataframe)

    assert report["total_return_candidate_rows"] == 1
    assert report["unique_invoices"] == 1
    assert report["unique_products"] == 1
    assert report["unique_customers"] == 1
    assert report["total_negative_quantity"] == -3
    assert report["total_transaction_value"] == -8.25


def test_generates_country_summary() -> None:
    """Verify country-level return candidate summary."""
    investigator = ReturnInvestigator()
    dataframe = create_test_dataframe()

    report = investigator.investigate(dataframe)

    country_summary = report["country_summary"]

    assert isinstance(country_summary, list)
    assert len(country_summary) == 1
    assert country_summary[0]["country"] == "Germany"
    assert country_summary[0]["transaction_rows"] == 1


def test_returns_sample_records() -> None:
    """Verify sample records are included in the report."""
    investigator = ReturnInvestigator()
    dataframe = create_test_dataframe()

    report = investigator.investigate(dataframe)

    sample_records = report["sample_records"]

    assert isinstance(sample_records, list)
    assert len(sample_records) == 1
    assert sample_records[0]["invoice"] == "536367"
    assert sample_records[0]["quantity"] == -3


def test_does_not_modify_source_dataframe() -> None:
    """Verify investigation does not change the source DataFrame."""
    investigator = ReturnInvestigator()
    dataframe = create_test_dataframe()
    original_dataframe = dataframe.copy(deep=True)

    investigator.investigate(dataframe)

    pd.testing.assert_frame_equal(dataframe, original_dataframe)
