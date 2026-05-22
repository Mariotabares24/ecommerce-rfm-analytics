-- ═══════════════════════════════════════════════════════════════════════════
--  E-commerce RFM Analytics Pipeline — PostgreSQL Schema
--  Target DB: ecommerce_rfm_db
--  Run with: psql -U postgres -d ecommerce_rfm_db -f sql/01_create_schema.sql
-- ═══════════════════════════════════════════════════════════════════════════

-- Drop dependent tables first (idempotent reruns during development)
DROP TABLE IF EXISTS segment_insights      CASCADE;
DROP TABLE IF EXISTS sentiment_summary     CASCADE;
DROP TABLE IF EXISTS review_sentiment      CASCADE;
DROP TABLE IF EXISTS feature_importance    CASCADE;
DROP TABLE IF EXISTS churn_predictions     CASCADE;
DROP TABLE IF EXISTS kmeans_clusters       CASCADE;
DROP TABLE IF EXISTS rfm_scores            CASCADE;
DROP TABLE IF EXISTS quarantine            CASCADE;
DROP TABLE IF EXISTS data_quality_log      CASCADE;
DROP TABLE IF EXISTS reviews               CASCADE;
DROP TABLE IF EXISTS payments              CASCADE;
DROP TABLE IF EXISTS order_items           CASCADE;
DROP TABLE IF EXISTS orders                CASCADE;
DROP TABLE IF EXISTS products              CASCADE;
DROP TABLE IF EXISTS sellers               CASCADE;
DROP TABLE IF EXISTS customers             CASCADE;
DROP TABLE IF EXISTS geolocation           CASCADE;

-- ─── Raw / canonical tables ────────────────────────────────────────────────

CREATE TABLE customers (
    customer_id              VARCHAR(50) PRIMARY KEY,
    customer_unique_id       VARCHAR(50) NOT NULL,
    customer_zip_code_prefix VARCHAR(10),
    customer_city            VARCHAR(100),
    customer_state           CHAR(2)
);

CREATE TABLE sellers (
    seller_id              VARCHAR(50) PRIMARY KEY,
    seller_zip_code_prefix VARCHAR(10),
    seller_city            VARCHAR(100),
    seller_state           CHAR(2)
);

CREATE TABLE products (
    product_id            VARCHAR(50) PRIMARY KEY,
    product_category_name VARCHAR(100),
    product_weight_g      INTEGER,
    product_length_cm     INTEGER
);

CREATE TABLE geolocation (
    geolocation_id            SERIAL PRIMARY KEY,
    geolocation_zip_code_prefix VARCHAR(10),
    geolocation_lat           NUMERIC(10,7),
    geolocation_lng           NUMERIC(10,7),
    geolocation_city          VARCHAR(100),
    geolocation_state         CHAR(2)
);

CREATE TABLE orders (
    order_id                       VARCHAR(50) PRIMARY KEY,
    customer_id                    VARCHAR(50) NOT NULL,
    customer_unique_id             VARCHAR(50),
    order_status                   VARCHAR(30),
    order_purchase_timestamp       TIMESTAMP,
    order_delivered_customer_date  TIMESTAMP,
    order_estimated_delivery_date  TIMESTAMP,
    delivery_days                  NUMERIC(8,2),
    delivery_delay_days            NUMERIC(8,2),
    created_at                     TIMESTAMP DEFAULT NOW()
);

CREATE TABLE order_items (
    order_item_id SERIAL PRIMARY KEY,
    order_id      VARCHAR(50) REFERENCES orders(order_id),
    product_id    VARCHAR(50),
    seller_id     VARCHAR(50),
    price         NUMERIC(10,2),
    freight_value NUMERIC(10,2),
    item_total    NUMERIC(10,2)
);

CREATE TABLE payments (
    payment_id           SERIAL PRIMARY KEY,
    order_id             VARCHAR(50) REFERENCES orders(order_id),
    payment_type         VARCHAR(30),
    payment_installments INTEGER,
    payment_value        NUMERIC(12,2)
);

CREATE TABLE reviews (
    review_id              VARCHAR(50) PRIMARY KEY,
    order_id               VARCHAR(50) REFERENCES orders(order_id),
    review_score           INTEGER CHECK (review_score BETWEEN 1 AND 5),
    review_comment_message TEXT,
    review_creation_date   TIMESTAMP
);

-- ─── Derived / computed tables ─────────────────────────────────────────────

CREATE TABLE rfm_scores (
    customer_unique_id VARCHAR(50) PRIMARY KEY,
    recency_days       INTEGER,
    frequency          INTEGER,
    monetary           NUMERIC(12,2),
    r_score            INTEGER CHECK (r_score BETWEEN 1 AND 5),
    f_score            INTEGER CHECK (f_score BETWEEN 1 AND 5),
    m_score            INTEGER CHECK (m_score BETWEEN 1 AND 5),
    rfm_composite      NUMERIC(5,2),
    cluster_id         INTEGER,
    clv_estimate       NUMERIC(12,2),
    is_churn_risk      BOOLEAN,
    churn_probability  NUMERIC(5,4),
    computed_at        TIMESTAMP DEFAULT NOW()
);

CREATE TABLE kmeans_clusters (
    cluster_id          INTEGER PRIMARY KEY,           -- 0 through 3 (exactly 4 clusters)
    cluster_label       VARCHAR(50),                   -- e.g. 'Champions', 'At Risk', 'New Customers', 'Hibernating'
    size                INTEGER,
    avg_recency         NUMERIC(8,2),
    avg_frequency       NUMERIC(8,2),
    avg_monetary        NUMERIC(12,2),
    churn_rate          NUMERIC(5,4),
    top_categories      TEXT,                          -- comma-separated top 3
    avg_delivery_days   NUMERIC(6,2),
    avg_sentiment_score NUMERIC(5,4),
    computed_at         TIMESTAMP DEFAULT NOW()
);

CREATE TABLE churn_predictions (
    prediction_id      SERIAL PRIMARY KEY,
    customer_unique_id VARCHAR(50),
    churn_probability  NUMERIC(5,4),
    predicted_churn    BOOLEAN,
    model_version      VARCHAR(20) DEFAULT 'xgboost_v1',
    predicted_at       TIMESTAMP DEFAULT NOW()
);

CREATE TABLE feature_importance (
    feature_id      SERIAL PRIMARY KEY,
    feature_name    VARCHAR(100),
    shap_importance NUMERIC(10,6),
    rank            INTEGER,
    computed_at     TIMESTAMP DEFAULT NOW()
);

CREATE TABLE review_sentiment (
    sentiment_id          SERIAL PRIMARY KEY,
    review_id             VARCHAR(50),
    order_id              VARCHAR(50),
    sentiment_label       VARCHAR(10) CHECK (sentiment_label IN ('POSITIVE', 'NEGATIVE')),
    sentiment_score       NUMERIC(5,4),
    product_category_name VARCHAR(100),
    delivery_days         NUMERIC(8,2),
    review_score          INTEGER,
    analyzed_at           TIMESTAMP DEFAULT NOW()
);

CREATE TABLE sentiment_summary (
    summary_id           SERIAL PRIMARY KEY,
    dimension            VARCHAR(30),     -- 'category', 'seller', 'delivery_band'
    dimension_value      VARCHAR(100),
    positive_count       INTEGER,
    negative_count       INTEGER,
    positive_pct         NUMERIC(5,4),
    avg_sentiment_score  NUMERIC(5,4),
    avg_delivery_days    NUMERIC(6,2),
    computed_at          TIMESTAMP DEFAULT NOW()
);

CREATE TABLE segment_insights (
    insight_id   SERIAL PRIMARY KEY,
    segment_id   INTEGER REFERENCES kmeans_clusters(cluster_id),
    insight_text TEXT,
    generated_at TIMESTAMP DEFAULT NOW()
);

CREATE TABLE data_quality_log (
    log_id           SERIAL PRIMARY KEY,
    check_name       VARCHAR(100),
    table_name       VARCHAR(50),
    records_affected INTEGER,
    action_taken     VARCHAR(50),
    rationale        TEXT,
    logged_at        TIMESTAMP DEFAULT NOW()
);

CREATE TABLE quarantine (
    quarantine_id   SERIAL PRIMARY KEY,
    source_table    VARCHAR(50),
    original_key    VARCHAR(100),
    failure_reason  VARCHAR(200),
    raw_data        JSONB,
    quarantined_at  TIMESTAMP DEFAULT NOW()
);

-- ─── Indexes ───────────────────────────────────────────────────────────────

CREATE INDEX idx_orders_customer_unique_id ON orders(customer_unique_id);
CREATE INDEX idx_orders_purchase_ts        ON orders(order_purchase_timestamp);
CREATE INDEX idx_orders_status             ON orders(order_status);

CREATE INDEX idx_order_items_order_id      ON order_items(order_id);
CREATE INDEX idx_order_items_product_id    ON order_items(product_id);

CREATE INDEX idx_rfm_cluster_id            ON rfm_scores(cluster_id);

CREATE INDEX idx_sentiment_category        ON review_sentiment(product_category_name);
CREATE INDEX idx_sentiment_label           ON review_sentiment(sentiment_label);

CREATE INDEX idx_churn_predicted           ON churn_predictions(predicted_churn);
CREATE INDEX idx_churn_probability         ON churn_predictions(churn_probability);

-- ─── Verification ──────────────────────────────────────────────────────────
-- Run after schema creation to confirm all 17 tables exist:
-- SELECT tablename FROM pg_tables WHERE schemaname = 'public' ORDER BY tablename;
