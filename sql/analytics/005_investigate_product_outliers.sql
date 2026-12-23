-- Investigate unusually high product quantities

SELECT
    f.invoice,
    d.full_date,
    p.stock_code,
    p.description,
    f.quantity,
    f.unit_price,
    f.gross_transaction_value,
    f.transaction_type
FROM warehouse.fact_sales AS f
INNER JOIN warehouse.dim_product AS p
    ON f.product_key = p.product_key
INNER JOIN warehouse.dim_date AS d
    ON f.date_key = d.date_key
WHERE p.stock_code = '23843'
ORDER BY f.quantity DESC;