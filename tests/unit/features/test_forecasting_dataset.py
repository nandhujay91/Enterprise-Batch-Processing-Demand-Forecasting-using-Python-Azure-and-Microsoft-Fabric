"""Tests for forecasting dataset preparation."""

import pandas as pd
import pytest

from enterprise_batch_processing.features.forecasting_dataset import (
    ForecastingDatasetBuilder,
)


@pytest.fixture
def monthly_demand() -> pd.DataFrame:
    """Create sample monthly demand data for testing."""

    records = []

    for product_key, stock_code, description, months in [
        (1, "10001", "PRODUCT A", [1, 2, 4]),
        (2, "10002", "PRODUCT B", [1, 2]),
    ]:
        for month in months:
            records.append(
                {
                    "product_key": product_key,
                    "stock_code": stock_code,
                    "description": description,
                    "year": 2011,
                    "month": month,
                    "monthly_units_sold": 100,
                    "unique_invoices": 10,
                    "sales_transaction_lines": 12,
                    "month_start": pd.Timestamp(
                        year=2011,
                        month=month,
                        day=1,
                    ),
                }
            )

    return pd.DataFrame(records)


def test_build_applies_product_eligibility(
    monthly_demand: pd.DataFrame,
) -> None:
    """Only products meeting the minimum history threshold are included."""

    builder = ForecastingDatasetBuilder(
        minimum_observed_months=3,
    )

    result = builder.build(monthly_demand)

    assert result["product_key"].nunique() == 1
    assert result["product_key"].unique().tolist() == [1]


def test_build_uses_training_history_for_eligibility() -> None:
    """Future observations must not influence product eligibility."""

    records = []

    product_months = {
        1: [1, 2, 3],
        2: [1, 2, 7, 8, 9],
    }

    for product_key, months in product_months.items():
        for month in months:
            records.append(
                {
                    "product_key": product_key,
                    "stock_code": f"1000{product_key}",
                    "description": f"PRODUCT {product_key}",
                    "year": 2011,
                    "month": month,
                    "monthly_units_sold": 100,
                    "unique_invoices": 10,
                    "sales_transaction_lines": 12,
                    "month_start": pd.Timestamp(
                        year=2011,
                        month=month,
                        day=1,
                    ),
                }
            )

    data = pd.DataFrame(records)

    builder = ForecastingDatasetBuilder(
        minimum_observed_months=3,
        training_cutoff="2011-07-01",
    )

    result = builder.build(data)

    # Product 1 has three training months and is eligible.
    # Product 2 has only two training months.
    # Its later observations must not make it eligible.
    assert result["product_key"].unique().tolist() == [1]


def test_build_fills_missing_months_with_zero(
    monthly_demand: pd.DataFrame,
) -> None:
    """Missing internal product months are represented as zero demand."""

    builder = ForecastingDatasetBuilder(
        minimum_observed_months=3,
    )

    result = builder.build(monthly_demand)

    missing_month = result.loc[
        (result["product_key"] == 1) & (result["month"] == 3)
    ].iloc[0]

    assert missing_month["monthly_units_sold"] == 0
    assert missing_month["unique_invoices"] == 0
    assert missing_month["sales_transaction_lines"] == 0
    assert not missing_month["is_observed"]


def test_build_extends_all_products_to_dataset_end() -> None:
    """Every eligible product must extend to the final complete month."""

    records = []

    product_months = {
        1: [1, 2, 3],
        2: [1, 2, 3, 4, 5, 6],
    }

    for product_key, months in product_months.items():
        for month in months:
            records.append(
                {
                    "product_key": product_key,
                    "stock_code": f"1000{product_key}",
                    "description": f"PRODUCT {product_key}",
                    "year": 2011,
                    "month": month,
                    "monthly_units_sold": 100,
                    "unique_invoices": 10,
                    "sales_transaction_lines": 12,
                    "month_start": pd.Timestamp(
                        year=2011,
                        month=month,
                        day=1,
                    ),
                }
            )

    data = pd.DataFrame(records)

    builder = ForecastingDatasetBuilder(
        minimum_observed_months=3,
    )

    result = builder.build(data)

    # Product 1 has no observed sales from April to June.
    product_a = result.loc[result["product_key"] == 1]

    assert len(product_a) == 6
    assert product_a["month_start"].max() == pd.Timestamp(2011, 6, 1)

    # April, May and June must be represented as zero demand.
    zero_demand_months = product_a.loc[product_a["month"].isin([4, 5, 6])]

    assert len(zero_demand_months) == 3
    assert zero_demand_months["monthly_units_sold"].eq(0).all()
    assert zero_demand_months["unique_invoices"].eq(0).all()
    assert zero_demand_months["sales_transaction_lines"].eq(0).all()
    assert not zero_demand_months["is_observed"].any()


def test_build_excludes_december_2011(
    monthly_demand: pd.DataFrame,
) -> None:
    """Incomplete December 2011 records are excluded."""

    december = monthly_demand.iloc[[0]].copy()
    december["year"] = 2011
    december["month"] = 12
    december["month_start"] = pd.Timestamp(2011, 12, 1)

    data = pd.concat(
        [monthly_demand, december],
        ignore_index=True,
    )

    builder = ForecastingDatasetBuilder(
        minimum_observed_months=3,
    )

    result = builder.build(data)

    assert not result["month_start"].eq(pd.Timestamp(2011, 12, 1)).any()


def test_build_rejects_duplicate_product_months(
    monthly_demand: pd.DataFrame,
) -> None:
    """Duplicate product-month input records are rejected."""

    duplicate = pd.concat(
        [monthly_demand, monthly_demand.iloc[[0]]],
        ignore_index=True,
    )

    builder = ForecastingDatasetBuilder(
        minimum_observed_months=2,
    )

    with pytest.raises(ValueError, match="Duplicate product-month"):
        builder.build(duplicate)


def test_builder_rejects_invalid_threshold() -> None:
    """A minimum history threshold below one is rejected."""

    with pytest.raises(ValueError, match="at least 1"):
        ForecastingDatasetBuilder(
            minimum_observed_months=0,
        )


def test_builder_rejects_invalid_cutoff_order() -> None:
    """Training cutoff must be earlier than incomplete month cutoff."""

    with pytest.raises(
        ValueError,
        match="training_cutoff must be earlier",
    ):
        ForecastingDatasetBuilder(
            minimum_observed_months=3,
            training_cutoff="2011-12-01",
            incomplete_month_cutoff="2011-12-01",
        )
