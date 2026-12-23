-- Customer RFM Scoring
-- Assign scores from 1 to 5 for Recency, Frequency and Monetary Value.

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

rfm_values AS (
    SELECT
        customer_id,
        last_purchase_date,
        DATE '2011-12-09' - last_purchase_date AS recency_days,
        purchase_frequency,
        COALESCE(monetary_value, 0) AS monetary_value
    FROM customer_metrics
),

rfm_scores AS (
    SELECT
        *,

        -- Lower recency days receive a higher score.
        NTILE(5) OVER (
            ORDER BY recency_days DESC
        ) AS recency_score,

        NTILE(5) OVER (
            ORDER BY purchase_frequency ASC
        ) AS frequency_score,

        NTILE(5) OVER (
            ORDER BY monetary_value ASC
        ) AS monetary_score

    FROM rfm_values
)

SELECT
    customer_id,
    last_purchase_date,
    recency_days,
    purchase_frequency,
    monetary_value,
    recency_score,
    frequency_score,
    monetary_score,

    recency_score::TEXT
        || frequency_score::TEXT
        || monetary_score::TEXT AS rfm_segment_score

FROM rfm_scores

ORDER BY
    recency_score DESC,
    frequency_score DESC,
    monetary_score DESC;