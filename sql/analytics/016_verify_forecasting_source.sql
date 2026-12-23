SELECT
    'fact_sales' AS table_name,
    COUNT(*) AS row_count
FROM warehouse.fact_sales

UNION ALL

SELECT
    'dim_product',
    COUNT(*)
FROM warehouse.dim_product

UNION ALL

SELECT
    'dim_date',
    COUNT(*)
FROM warehouse.dim_date;