-- RFM Score Distribution

WITH customer_metrics AS (
    SELECT
        c.customer_id,

        MAX(d.full_date) FILTER (
            WHERE f.transaction_type = 'SALE'
        ) AS last_purchase_date,

        COUNT(DISTINCT f.invoice) FILTER (
            WHERE f.transaction_type = 'SALE'
        ) AS purchase_frequency,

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
        ) AS monetary_value

    FROM warehouse.fact_sales AS f

    INNER JOIN warehouse.dim_customer AS c
        ON f.customer_key = c.customer_key

    INNER JOIN warehouse.dim_date AS d
        ON f.date_key = d.date_key

    WHERE c.customer_id IS NOT NULL

    GROUP BY c.customer_id
),

rfm_scores AS (
    SELECT
        customer_id,

        NTILE(5) OVER (
            ORDER BY
                (DATE '2011-12-09' - last_purchase_date) DESC
        ) AS recency_score,

        NTILE(5) OVER (
            ORDER BY purchase_frequency ASC
        ) AS frequency_score,

        NTILE(5) OVER (
            ORDER BY monetary_value ASC NULLS FIRST
        ) AS monetary_score

    FROM customer_metrics
)

SELECT
    recency_score,
    frequency_score,
    monetary_score,

    recency_score::TEXT
        || frequency_score::TEXT
        || monetary_score::TEXT AS rfm_score,

    COUNT(*) AS customer_count

FROM rfm_scores

GROUP BY
    recency_score,
    frequency_score,
    monetary_score

ORDER BY customer_count DESC;