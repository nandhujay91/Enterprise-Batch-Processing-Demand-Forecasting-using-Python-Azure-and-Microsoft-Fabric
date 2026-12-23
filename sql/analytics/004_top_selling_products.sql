-- Top 20 products by sales value

SELECT
    p.stock_code,
    p.description,
    COUNT(*) AS sales_transactions,
    SUM(f.quantity) AS total_quantity_sold,
    ROUND(
        SUM(f.gross_transaction_value)::NUMERIC,
        2
    ) AS total_sales_value
FROM warehouse.fact_sales AS f
INNER JOIN warehouse.dim_product AS p
    ON f.product_key = p.product_key
WHERE f.transaction_type = 'SALE'
GROUP BY
    p.stock_code,
    p.description
ORDER BY
    total_sales_value DESC
LIMIT 20;