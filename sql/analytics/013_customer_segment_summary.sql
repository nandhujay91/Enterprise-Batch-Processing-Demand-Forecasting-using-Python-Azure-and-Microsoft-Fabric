-- Customer Segment Summary
-- Count customers and calculate monetary value by segment.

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
        DATE '2011-12-09' - last_purchase_date AS recency_days,
        purchase_frequency,
        COALESCE(monetary_value, 0) AS monetary_value
    FROM customer_metrics
),

rfm_scores AS (
    SELECT
        *,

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
),

customer_segments AS (
    SELECT
        *,

        CASE
            WHEN recency_score >= 4
                 AND frequency_score >= 4
                 AND monetary_score >= 4
                THEN 'Champions'

            WHEN recency_score >= 3
                 AND frequency_score >= 4
                THEN 'Loyal Customers'

            WHEN recency_score >= 4
                 AND frequency_score BETWEEN 2 AND 3
                THEN 'Potential Loyalists'

            WHEN recency_score = 5
                 AND frequency_score = 1
                THEN 'New Customers'

            WHEN recency_score <= 2
                 AND frequency_score >= 4
                 AND monetary_score >= 4
                THEN 'Cannot Lose Them'

            WHEN recency_score <= 2
                 AND frequency_score >= 3
                 AND monetary_score >= 3
                THEN 'At Risk'

            WHEN recency_score = 1
                 AND frequency_score <= 2
                 AND monetary_score <= 2
                THEN 'Hibernating'

            ELSE 'Others'
        END AS customer_segment

    FROM rfm_scores
)

SELECT
    customer_segment,
    COUNT(*) AS customer_count,
    ROUND(AVG(monetary_value), 2) AS average_customer_value,
    ROUND(SUM(monetary_value), 2) AS total_monetary_value

FROM customer_segments

GROUP BY customer_segment

ORDER BY customer_count DESC;