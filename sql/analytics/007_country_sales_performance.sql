-- Country-level net sales performance

SELECT
    co.country_name,
    COUNT(*) AS transaction_count,
    COUNT(DISTINCT f.invoice) AS unique_invoices,
    SUM(f.quantity) AS net_quantity,
    ROUND(
        SUM(f.gross_transaction_value)::NUMERIC,
        2
    ) AS net_sales_value
FROM warehouse.fact_sales AS f
INNER JOIN warehouse.dim_country AS co
    ON f.country_key = co.country_key
WHERE f.transaction_type IN ('SALE', 'CANCELLATION')
GROUP BY co.country_name
ORDER BY net_sales_value DESC
LIMIT 20;