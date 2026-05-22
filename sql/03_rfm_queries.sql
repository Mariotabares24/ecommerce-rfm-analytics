-- ═══════════════════════════════════════════════════════════════════════════
--  Phase 4: RFM and cohort SQL.
--  These are the reference queries used by src/rfm_engine.py
-- ═══════════════════════════════════════════════════════════════════════════

-- ─── Customer-level RFM aggregation ────────────────────────────────────────
WITH ref_date AS (
    SELECT MAX(order_purchase_timestamp) AS ref FROM orders
),
customer_orders AS (
    SELECT
        o.customer_unique_id,
        MAX(o.order_purchase_timestamp) AS last_order_date,
        MIN(o.order_purchase_timestamp) AS first_order_date,
        COUNT(DISTINCT o.order_id)      AS frequency,
        SUM(p.payment_value)            AS monetary
    FROM orders o
    JOIN payments p ON o.order_id = p.order_id
    GROUP BY o.customer_unique_id
)
SELECT
    c.customer_unique_id,
    EXTRACT(DAY FROM (rd.ref - c.last_order_date))::INT                  AS recency_days,
    c.frequency,
    c.monetary,
    c.first_order_date,
    c.last_order_date,
    EXTRACT(DAY FROM (c.last_order_date - c.first_order_date)) / 365.0   AS lifespan_years
FROM customer_orders c CROSS JOIN ref_date rd;


-- ─── Monthly cohort retention (long format) ────────────────────────────────
WITH cohorts AS (
    SELECT
        customer_unique_id,
        DATE_TRUNC('month', MIN(order_purchase_timestamp)) AS cohort_month
    FROM orders
    GROUP BY customer_unique_id
),
order_months AS (
    SELECT
        o.customer_unique_id,
        DATE_TRUNC('month', o.order_purchase_timestamp) AS order_month,
        c.cohort_month,
        EXTRACT(YEAR  FROM AGE(DATE_TRUNC('month', o.order_purchase_timestamp), c.cohort_month)) * 12
        + EXTRACT(MONTH FROM AGE(DATE_TRUNC('month', o.order_purchase_timestamp), c.cohort_month)) AS months_since_first
    FROM orders o
    JOIN cohorts c USING (customer_unique_id)
)
SELECT
    cohort_month,
    months_since_first::INT,
    COUNT(DISTINCT customer_unique_id) AS customers
FROM order_months
GROUP BY cohort_month, months_since_first
ORDER BY cohort_month, months_since_first;
