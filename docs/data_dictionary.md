# Data Dictionary

All tables in `ecommerce_rfm_db`. Types are PostgreSQL types; "→" indicates a foreign key reference.

## `orders`
| Field | Type | Description | Example | Notes |
|---|---|---|---|---|
| order_id | VARCHAR(50) | PK | `e481f51c…` | From Olist |
| customer_id | VARCHAR(50) | FK customers.customer_id | `9ef432eb…` | Per-order customer alias |
| customer_unique_id | VARCHAR(50) | Persistent customer identifier | `7c396fd4…` | Joined in from customers at ingest |
| order_status | VARCHAR(30) | Order lifecycle | `delivered`, `canceled` | Canceled removed in cleaning rule #2 |
| order_purchase_timestamp | TIMESTAMP | Purchase time | `2017-10-02 10:56:33` | Anchor for recency |
| order_delivered_customer_date | TIMESTAMP | Actual delivery | `2017-10-10 21:25:13` | Nullable |
| order_estimated_delivery_date | TIMESTAMP | Promised delivery | `2017-10-18` |  |
| delivery_days | NUMERIC(8,2) | Derived: delivered − purchased (days) | `8.45` | NULL if delivered date null; negative values nullified in rule #3 |
| delivery_delay_days | NUMERIC(8,2) | Derived: delivered − estimated | `-7.55` (early) | Negative = early |
| created_at | TIMESTAMP | Row insertion ts | `2026-05-21 12:00` | DEFAULT NOW() |

## `order_items`
| Field | Type | Description | Notes |
|---|---|---|---|
| order_item_id | SERIAL PK | Synthetic | |
| order_id | VARCHAR(50) | → orders.order_id | |
| product_id | VARCHAR(50) | → products.product_id | |
| seller_id | VARCHAR(50) | → sellers.seller_id | |
| price | NUMERIC(10,2) | Item price (BRL) | |
| freight_value | NUMERIC(10,2) | Shipping fee | Negative values set to 0 by rule #10 |
| item_total | NUMERIC(10,2) | price + freight_value | Derived at ingest |

## `customers`, `sellers`, `products`, `geolocation`
Direct mappings of the corresponding Olist CSVs; see schema file for column lists.

## `payments`, `reviews`
| Field | Type | Notes |
|---|---|---|
| payments.payment_value | NUMERIC(12,2) | ≤ 0 quarantined in rule #5 |
| reviews.review_score | INTEGER (1–5) | CHECK constraint; rule #8 quarantines OOR |
| reviews.review_comment_message | TEXT | Used by sentiment NLP |

## `rfm_scores`
| Field | Type | Description |
|---|---|---|
| customer_unique_id | VARCHAR(50) PK | |
| recency_days | INTEGER | Days since last order |
| frequency | INTEGER | Distinct order count |
| monetary | NUMERIC(12,2) | Sum of payment_value |
| r_score / f_score / m_score | INTEGER (1–5) | Quintile scores (R inverted) |
| rfm_composite | NUMERIC(5,2) | (r+f+m)/3 |
| cluster_id | INTEGER | K-means assignment 0–3 |
| clv_estimate | NUMERIC(12,2) | AOV × frequency × lifespan_years |
| is_churn_risk | BOOLEAN | Filled by XGBoost predictions |
| churn_probability | NUMERIC(5,4) | 0.0000–1.0000 |
| computed_at | TIMESTAMP | DEFAULT NOW() |

## `kmeans_clusters`
Exactly 4 rows (cluster IDs 0–3). Fields: `cluster_label`, `size`, `avg_recency`, `avg_frequency`, `avg_monetary`, `churn_rate`, `top_categories`, `avg_delivery_days`, `avg_sentiment_score`.

## `churn_predictions`
| Field | Type | Notes |
|---|---|---|
| customer_unique_id | VARCHAR(50) | |
| churn_probability | NUMERIC(5,4) | Predicted probability of churn |
| predicted_churn | BOOLEAN | threshold 0.5 |
| model_version | VARCHAR(20) | `xgboost_v1` |

## `feature_importance`
Top-10 features by mean |SHAP value|, ranked 1–10.

## `review_sentiment`
Per-review DistilBERT output joined with product category and delivery days. `sentiment_label` ∈ {`POSITIVE`, `NEGATIVE`}.

## `sentiment_summary`
Long format. `dimension` ∈ {`category`, `seller`, `delivery_band`}. Each row aggregates positive/negative counts, positive %, avg score, and avg delivery days for that dimension value.

## `segment_insights`
Exactly 4 rows (one per K-means cluster). `insight_text` is the LLM output from `claude-haiku-4-5-20251001`.

## `data_quality_log`
Exactly 10 rows after cleaning runs once. Captures `check_name`, `table_name`, `records_affected`, `action_taken`, `rationale`.

## `quarantine`
Records removed from main tables by cleaning rules 1, 5, 7, 8. `raw_data` stored as JSONB so the original record is reconstructable.
