-- RFM Validation: Customer Count and Monetary Reconciliation

SELECT
    COUNT(*) AS total_customer_records,
    COUNT(DISTINCT customer_id) AS unique_customers,
    COUNT(*) FILTER (
        WHERE customer_id IS NULL
    ) AS null_customer_ids
FROM warehouse.dim_customer
WHERE customer_id IS NOT NULL;