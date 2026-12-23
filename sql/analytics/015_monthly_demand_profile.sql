-- Monthly demand profile for forecasting

SELECT
    d.year,
    d.month,
    COUNT(*) AS sales_transaction_lines,
    COUNT(DISTINCT f.product_key) AS active_products,
    SUM(f.quantity) AS monthly_units_sold,
    COUNT(DISTINCT f.invoice) AS unique_invoices
FROM warehouse.fact_sales AS f
JOIN warehouse.dim_date AS d
    ON f.date_key = d.date_key
WHERE f.transaction_type = 'SALE'
GROUP BY
    d.year,
    d.month
ORDER BY
    d.year,
    d.month;