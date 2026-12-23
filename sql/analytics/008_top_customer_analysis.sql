-- Top 20 customers by net transaction value

SELECT
    c.customer_id,
    COUNT(*) AS transaction_count,
    COUNT(DISTINCT f.invoice) AS unique_invoices,
    SUM(f.quantity) AS net_quantity,
    ROUND(
        SUM(f.gross_transaction_value)::NUMERIC,
        2
    ) AS net_transaction_value
FROM warehouse.fact_sales AS f
INNER JOIN warehouse.dim_customer AS c
    ON f.customer_key = c.customer_key
WHERE
    f.transaction_type IN ('SALE', 'CANCELLATION')
    AND c.customer_id IS NOT NULL
GROUP BY c.customer_id
ORDER BY net_transaction_value DESC
LIMIT 20;