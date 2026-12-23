# Gold Data Model Architecture

## 1. Purpose

The Gold layer provides business-ready, structured datasets for retail analytics, KPI reporting, and demand forecasting.

It is built from validated Silver datasets using a dimensional modelling approach.

## 2. Proposed Data Model

The Gold layer will contain one central fact table and four dimension tables.

### 2.1 Fact Table

**Table: `fact_sales`**

Grain: One row per source transaction line.

Proposed columns:

| Column | Description |
|---|---|
| sales_key | Surrogate primary key |
| invoice | Source invoice identifier |
| product_key | Product dimension reference |
| customer_key | Customer dimension reference |
| date_key | Date dimension reference |
| country_key | Country dimension reference |
| quantity | Transaction quantity |
| unit_price | Unit transaction price |
| gross_transaction_value | Quantity multiplied by unit price |
| transaction_type | Sale, cancellation, or adjustment candidate |

### 2.2 Dimension Tables

**Table: `dim_product`**

- product_key
- stock_code
- description

**Table: `dim_customer`**

- customer_key
- customer_id

Missing customer identifiers will be represented by an unknown customer member.

**Table: `dim_date`**

- date_key
- full_date
- day
- month
- month_name
- quarter
- year
- weekday

**Table: `dim_country`**

- country_key
- country_name

## 3. Relationships

- `fact_sales.product_key` references `dim_product.product_key`.
- `fact_sales.customer_key` references `dim_customer.customer_key`.
- `fact_sales.date_key` references `dim_date.date_key`.
- `fact_sales.country_key` references `dim_country.country_key`.

The model follows a star-schema design.

## 4. Business Rules

1. Preserve the original transaction-line grain.
2. Do not automatically delete duplicate records.
3. Preserve negative quantities.
4. Identify cancellation invoices using the source invoice identifier.
5. Do not assume every negative quantity is a confirmed return.
6. Retain zero-price transactions and classify them separately where appropriate.
7. Preserve transactions with missing customer IDs using an unknown customer dimension member.
8. Calculate transaction value as quantity multiplied by unit price.
9. Keep source invoice identifiers for traceability.
10. Document all exclusions and transformations.

## 5. Analytics Requirements

The Gold layer should support:

- Revenue by month and year.
- Sales quantity by product.
- Top-selling products.
- Country-level revenue.
- Customer purchasing analysis.
- Cancellation and adjustment analysis.
- Monthly product demand for forecasting.

## 6. Forecasting Readiness

The Gold layer will provide the foundation for demand forecasting.

Forecasting data will be aggregated at an agreed grain, initially:

**Product × Month**

The forecasting dataset will distinguish normal sales activity from cancellation and adjustment records according to documented business rules.

## 7. Implementation Strategy

1. Build dimension tables from Silver data.
2. Build the fact table at transaction-line grain.
3. Apply and validate dimension keys.
4. Validate fact-to-dimension relationships.
5. Check record counts and financial totals.
6. Save Gold outputs in Parquet locally.
7. Later integrate the model with Microsoft Fabric Lakehouse and Warehouse.
