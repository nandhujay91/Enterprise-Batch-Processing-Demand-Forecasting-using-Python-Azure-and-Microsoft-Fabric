"""Unit tests for Silver business-rule analysis."""

import pandas as pd

from enterprise_batch_processing.validation.silver_business_analyzer import (
    SilverBusinessAnalyzer,
)


def create_test_dataframe() -> pd.DataFrame:
    """Create sample retail data for testing."""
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
                ["Product A", None, "Product C", "Product D"],
                dtype="string",
            ),
            "quantity": pd.Series([6, -2, 8, -1], dtype="Int64"),
            "invoice_date": pd.to_datetime(
                [
                    "2010-12-01",
                    "2010-12-01",
                    "2010-12-02",
                    "2010-12-02",
                ]
            ),
            "price": [2.55, 0.0, 2.75, -1.0],
            "customer_id": pd.Series(
                [17850, None, 13047, 13047],
                dtype="Int64",
            ),
            "country": pd.Series(
                ["United Kingdom", "France", "Germany", "Germany"],
                dtype="string",
            ),
        }
    )


def test_analyzes_business_metrics() -> None:
    """Verify business metrics are calculated correctly."""
    analyzer = SilverBusinessAnalyzer()
    dataframe = create_test_dataframe()

    report = analyzer.analyze(dataframe)

    assert report["total_rows"] == 4
    assert report["unique_invoices"] == 4
    assert report["unique_products"] == 3
    assert report["cancellation_invoice_rows"] == 1
    assert report["negative_quantity_rows"] == 2
    assert report["negative_quantity_with_c_invoice"] == 1
    assert report["negative_quantity_without_c_invoice"] == 1
    assert report["negative_price_rows"] == 1
    assert report["zero_price_rows"] == 1
    assert report["missing_customer_ids"] == 1
    assert report["missing_descriptions"] == 1


def test_detects_duplicate_rows() -> None:
    """Verify duplicate rows are counted."""
    analyzer = SilverBusinessAnalyzer()
    dataframe = create_test_dataframe()

    dataframe = pd.concat(
        [dataframe, dataframe.iloc[[0]]],
        ignore_index=True,
    )

    report = analyzer.analyze(dataframe)

    assert report["duplicate_rows"] == 1
    assert report["total_rows"] == 5


def test_does_not_modify_source_dataframe() -> None:
    """Verify analysis leaves the source DataFrame unchanged."""
    analyzer = SilverBusinessAnalyzer()
    dataframe = create_test_dataframe()
    original_dataframe = dataframe.copy(deep=True)

    analyzer.analyze(dataframe)

    pd.testing.assert_frame_equal(dataframe, original_dataframe)
