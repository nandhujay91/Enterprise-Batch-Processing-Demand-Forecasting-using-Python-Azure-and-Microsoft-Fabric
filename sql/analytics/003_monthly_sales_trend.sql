-- Monthly sales performance

SELECT
    d.year,
    d.month,
    d.month_name,
    COUNT(*) AS sales_transactions,
    COUNT(DISTINCT f.invoice) AS unique_invoices,
    SUM(f.quantity) AS total_quantity_sold,
    ROUND(
        SUM(f.gross_transaction_value)::NUMERIC,
        2
    ) AS total_sales_value
FROM warehouse.fact_sales AS f
INNER JOIN warehouse.dim_date AS d
    ON f.date_key = d.date_key
WHERE f.transaction_type = 'SALE'
GROUP BY
    d.year,
    d.month,
    d.month_name
ORDER BY
    d.year,
    d.month;