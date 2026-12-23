-- Business KPI summary by transaction type

SELECT
    transaction_type,
    COUNT(*) AS transaction_count,
    COUNT(DISTINCT invoice) AS unique_invoices,
    SUM(quantity) AS total_quantity,
    ROUND(SUM(gross_transaction_value)::NUMERIC, 2) AS total_transaction_value,
    ROUND(AVG(unit_price)::NUMERIC, 2) AS average_unit_price
FROM warehouse.fact_sales
GROUP BY transaction_type
ORDER BY transaction_type;