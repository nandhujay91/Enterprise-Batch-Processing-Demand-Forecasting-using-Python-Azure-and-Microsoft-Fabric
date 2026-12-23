"""Orchestrate the Gold warehouse data pipeline."""

import pandas as pd

from enterprise_batch_processing.warehouse.dimensions.country_dimension import (
    CountryDimensionBuilder,
)
from enterprise_batch_processing.warehouse.dimensions.customer_dimension import (
    CustomerDimensionBuilder,
)
from enterprise_batch_processing.warehouse.dimensions.date_dimension import (
    DateDimensionBuilder,
)
from enterprise_batch_processing.warehouse.dimensions.product_dimension import (
    ProductDimensionBuilder,
)
from enterprise_batch_processing.warehouse.facts.fact_sales import (
    FactSalesBuilder,
)


class GoldWarehousePipeline:
    """Build Gold warehouse dimensions and fact tables."""

    def __init__(self) -> None:
        """Initialize the Gold warehouse builders."""

        self.product_builder = ProductDimensionBuilder()
        self.customer_builder = CustomerDimensionBuilder()
        self.date_builder = DateDimensionBuilder()
        self.country_builder = CountryDimensionBuilder()
        self.fact_builder = FactSalesBuilder()

    def build(self, transactions: pd.DataFrame) -> dict[str, pd.DataFrame]:
        """Build all Gold dimensions and the sales fact table."""

        if transactions.empty:
            raise ValueError("Cannot build the Gold warehouse from an empty dataset.")

        # Build dimension tables.
        product_dimension = self.product_builder.build(transactions)

        customer_dimension = self.customer_builder.build(transactions)

        country_dimension = self.country_builder.build(transactions)

        # Generate the date dimension using the transaction date range.
        transaction_dates = pd.to_datetime(
            transactions["invoice_date"],
            errors="raise",
        )

        date_dimension = self.date_builder.build(
            start_date=transaction_dates.min(),
            end_date=transaction_dates.max(),
        )

        # Build the sales fact table using dimension keys.
        fact_sales = self.fact_builder.build(
            transactions=transactions,
            product_dimension=product_dimension,
            customer_dimension=customer_dimension,
            date_dimension=date_dimension,
            country_dimension=country_dimension,
        )

        return {
            "dim_product": product_dimension,
            "dim_customer": customer_dimension,
            "dim_date": date_dimension,
            "dim_country": country_dimension,
            "fact_sales": fact_sales,
        }
