-- Net product performance after cancellations

SELECT
    p.stock_code,
    p.description,
    COUNT(*) AS transaction_count,
    SUM(f.quantity) AS net_quantity,
    ROUND(
        SUM(f.gross_transaction_value)::NUMERIC,
        2
    ) AS net_sales_value
FROM warehouse.fact_sales AS f
INNER JOIN warehouse.dim_product AS p
    ON f.product_key = p.product_key
WHERE f.transaction_type IN ('SALE', 'CANCELLATION')
GROUP BY
    p.stock_code,
    p.description
ORDER BY
    net_sales_value DESC
LIMIT 20;