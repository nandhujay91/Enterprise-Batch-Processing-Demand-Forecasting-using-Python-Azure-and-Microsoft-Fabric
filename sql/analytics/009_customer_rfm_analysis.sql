-- Customer RFM Analysis
-- Calculate Recency, Frequency and Monetary Value for each customer.

WITH customer_metrics AS (
    SELECT
        c.customer_id,

        -- Recency: Most recent purchase date
        MAX(d.full_date) FILTER (
            WHERE f.transaction_type = 'SALE'
        ) AS last_purchase_date,

        -- Frequency: Number of distinct sale invoices
        COUNT(DISTINCT f.invoice) FILTER (
            WHERE f.transaction_type = 'SALE'
        ) AS purchase_frequency,

        -- Monetary: Sales value minus cancellation value
        ROUND(
            (
                SUM(f.gross_transaction_value) FILTER (
                    WHERE f.transaction_type IN (
                        'SALE',
                        'CANCELLATION'
                    )
                )
            )::NUMERIC,
            2
        ) AS net_transaction_value

    FROM warehouse.fact_sales AS f

    INNER JOIN warehouse.dim_customer AS c
        ON f.customer_key = c.customer_key

    INNER JOIN warehouse.dim_date AS d
        ON f.date_key = d.date_key

    WHERE c.customer_id IS NOT NULL

    GROUP BY c.customer_id
)

SELECT
    customer_id,
    last_purchase_date,

    -- Number of days since the last purchase
    DATE '2011-12-09' - last_purchase_date AS recency_days,

    purchase_frequency,

    COALESCE(net_transaction_value, 0) AS monetary_value

FROM customer_metrics

ORDER BY monetary_value DESC;