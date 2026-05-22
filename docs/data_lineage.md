# Data Lineage

```
Olist CSVs (8 files, data/raw/)
  ├── olist_customers_dataset.csv
  ├── olist_sellers_dataset.csv
  ├── olist_products_dataset.csv
  ├── olist_geolocation_dataset.csv
  ├── olist_orders_dataset.csv
  ├── olist_order_items_dataset.csv
  ├── olist_order_payments_dataset.csv
  └── olist_order_reviews_dataset.csv
        │
        ▼
  src/ingest.py
        │
        ▼
  PostgreSQL (ecommerce_rfm_db)
        ├── customers, sellers, products, geolocation     [reference]
        └── orders, order_items, payments, reviews        [transactional]
             │
             ▼
  src/clean.py
        ├── data_quality_log    (exactly 10 cleaning rules logged)
        └── quarantine          (records removed by rules 1, 5, 7, 8)
             │
             ▼
  src/rfm_engine.py
        ├── rfm_scores                (RFM quintiles + CLV per customer)
        ├── kmeans_clusters           (exactly 4 clusters, profiles)
        └── data/exports/cohort_retention.csv
        └── data/exports/customers_rfm.csv
        └── data/exports/cluster_profiles.csv
        └── data/exports/revenue_by_*.csv
             │
             ▼
  src/churn_model.py             (XGBoost, AUC + SHAP)
        ├── churn_predictions
        ├── feature_importance        (top-10 SHAP, ranked)
        ├── rfm_scores.is_churn_risk  (UPDATE)
        ├── kmeans_clusters.churn_rate (UPDATE)
        ├── reports/eda_charts/roc_curve.png
        └── reports/eda_charts/shap_summary.png
             │
             ▼
  src/sentiment_nlp.py           (DistilBERT SST-2)
        ├── review_sentiment
        ├── sentiment_summary         (category / seller / delivery_band)
        ├── kmeans_clusters.avg_sentiment_score (UPDATE)
        └── reports/eda_charts/sentiment_vs_delivery.png
             │
             ▼
  src/llm_insights.py            (Anthropic claude-haiku-4-5-20251001)
        ├── segment_insights          (exactly 4 rows)
        └── reports/segment_insights.md
             │
             ▼
  src/eda.py                     (8 additional charts)
        └── reports/eda_charts/*.png        (11 total with upstream)
             │
             ▼
  Consumption surfaces
        ├── src/dashboard.py          → Streamlit at localhost:8501
        ├── src/excel_report.py       → reports/ecommerce_report.xlsx
        └── docs/powerbi_dashboard_guide.md → manual Power BI rebuild from data/exports/
```
