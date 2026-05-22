-- ═══════════════════════════════════════════════════════════════════════════
--  Phase 3: Data profiling queries.
--  Run with: psql -U postgres -d ecommerce_rfm_db -f sql/02_data_profiling.sql
-- ═══════════════════════════════════════════════════════════════════════════

\echo '═══ NULL % per column — orders ═══'
SELECT
    ROUND(100.0 * SUM(CASE WHEN customer_unique_id IS NULL THEN 1 ELSE 0 END) / COUNT(*), 2)        AS pct_null_cuid,
    ROUND(100.0 * SUM(CASE WHEN order_purchase_timestamp IS NULL THEN 1 ELSE 0 END) / COUNT(*), 2)  AS pct_null_purchase,
    ROUND(100.0 * SUM(CASE WHEN order_delivered_customer_date IS NULL THEN 1 ELSE 0 END) / COUNT(*), 2) AS pct_null_delivered,
    ROUND(100.0 * SUM(CASE WHEN delivery_days IS NULL THEN 1 ELSE 0 END) / COUNT(*), 2)             AS pct_null_delivery_days
FROM orders;

\echo '═══ NULL % per column — order_items ═══'
SELECT
    ROUND(100.0 * SUM(CASE WHEN price IS NULL THEN 1 ELSE 0 END) / COUNT(*), 2)         AS pct_null_price,
    ROUND(100.0 * SUM(CASE WHEN freight_value IS NULL THEN 1 ELSE 0 END) / COUNT(*), 2) AS pct_null_freight
FROM order_items;

\echo '═══ NULL % per column — payments ═══'
SELECT
    ROUND(100.0 * SUM(CASE WHEN payment_value IS NULL THEN 1 ELSE 0 END) / COUNT(*), 2)        AS pct_null_value,
    ROUND(100.0 * SUM(CASE WHEN payment_type IS NULL THEN 1 ELSE 0 END) / COUNT(*), 2)         AS pct_null_type,
    ROUND(100.0 * SUM(CASE WHEN payment_installments IS NULL THEN 1 ELSE 0 END) / COUNT(*), 2) AS pct_null_installments
FROM payments;

\echo '═══ NULL % per column — reviews ═══'
SELECT
    ROUND(100.0 * SUM(CASE WHEN review_score IS NULL THEN 1 ELSE 0 END) / COUNT(*), 2)            AS pct_null_score,
    ROUND(100.0 * SUM(CASE WHEN review_comment_message IS NULL THEN 1 ELSE 0 END) / COUNT(*), 2)  AS pct_null_comment
FROM reviews;

\echo '═══ Distinct values — order_status / payment_type / customer_state ═══'
SELECT order_status, COUNT(*) AS n FROM orders GROUP BY order_status ORDER BY n DESC;
SELECT payment_type, COUNT(*) AS n FROM payments GROUP BY payment_type ORDER BY n DESC;
SELECT customer_state, COUNT(*) AS n FROM customers GROUP BY customer_state ORDER BY n DESC LIMIT 10;

\echo '═══ Numeric distributions ═══'
SELECT
    MIN(delivery_days) AS min_delivery, MAX(delivery_days) AS max_delivery, ROUND(AVG(delivery_days)::numeric, 2) AS avg_delivery,
    MIN(delivery_delay_days) AS min_delay, MAX(delivery_delay_days) AS max_delay, ROUND(AVG(delivery_delay_days)::numeric, 2) AS avg_delay
FROM orders;

SELECT
    MIN(payment_value) AS min_value, MAX(payment_value) AS max_value, ROUND(AVG(payment_value)::numeric, 2) AS avg_value
FROM payments;

\echo '═══ Suspicious / impossible values ═══'
SELECT COUNT(*) AS impossible_delivery_neg FROM orders WHERE delivery_days < 0;
SELECT COUNT(*) AS suspicious_delivery_gt365 FROM orders WHERE delivery_days > 365;
SELECT COUNT(*) AS reviews_out_of_range FROM reviews WHERE review_score < 1 OR review_score > 5;
