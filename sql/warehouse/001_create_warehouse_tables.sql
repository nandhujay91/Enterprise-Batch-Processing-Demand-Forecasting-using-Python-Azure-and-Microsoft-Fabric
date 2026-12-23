-- Dimension tables

CREATE TABLE IF NOT EXISTS warehouse.dim_country (
    country_key BIGINT PRIMARY KEY,
    country_name TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS warehouse.dim_customer (
    customer_key BIGINT PRIMARY KEY,
    customer_id BIGINT
);

CREATE TABLE IF NOT EXISTS warehouse.dim_date (
    date_key BIGINT PRIMARY KEY,
    full_date DATE NOT NULL,
    day INTEGER NOT NULL,
    month INTEGER NOT NULL,
    month_name TEXT NOT NULL,
    quarter INTEGER NOT NULL,
    year INTEGER NOT NULL,
    weekday TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS warehouse.dim_product (
    product_key BIGINT PRIMARY KEY,
    stock_code TEXT NOT NULL,
    description TEXT
);

-- Fact table

CREATE TABLE IF NOT EXISTS warehouse.fact_sales (
    sales_key BIGINT PRIMARY KEY,
    invoice TEXT NOT NULL,
    product_key BIGINT NOT NULL REFERENCES warehouse.dim_product(product_key),
    customer_key BIGINT NOT NULL REFERENCES warehouse.dim_customer(customer_key),
    date_key BIGINT NOT NULL REFERENCES warehouse.dim_date(date_key),
    country_key BIGINT NOT NULL REFERENCES warehouse.dim_country(country_key),
    quantity BIGINT,
    unit_price DOUBLE PRECISION,
    gross_transaction_value DOUBLE PRECISION,
    transaction_type TEXT NOT NULL
);

-- Indexes

CREATE INDEX IF NOT EXISTS idx_fact_sales_product
    ON warehouse.fact_sales(product_key);

CREATE INDEX IF NOT EXISTS idx_fact_sales_customer
    ON warehouse.fact_sales(customer_key);

CREATE INDEX IF NOT EXISTS idx_fact_sales_date
    ON warehouse.fact_sales(date_key);

CREATE INDEX IF NOT EXISTS idx_fact_sales_country
    ON warehouse.fact_sales(country_key);

CREATE INDEX IF NOT EXISTS idx_fact_sales_invoice
    ON warehouse.fact_sales(invoice);
