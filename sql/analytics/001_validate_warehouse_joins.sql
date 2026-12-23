SELECT
    COUNT(*) AS total_sales_rows,
    COUNT(DISTINCT f.invoice) AS unique_invoices,
    COUNT(DISTINCT f.product_key) AS products,
    COUNT(DISTINCT f.customer_key) AS customers,
    COUNT(DISTINCT f.country_key) AS countries
FROM warehouse.fact_sales AS f
INNER JOIN warehouse.dim_product AS p
    ON f.product_key = p.product_key
INNER JOIN warehouse.dim_customer AS c
    ON f.customer_key = c.customer_key
INNER JOIN warehouse.dim_date AS d
    ON f.date_key = d.date_key
INNER JOIN warehouse.dim_country AS co
    ON f.country_key = co.country_key;