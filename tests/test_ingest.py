import pandas as pd


def test_orders_table_has_rows(engine):
    n = pd.read_sql("SELECT COUNT(*) AS n FROM orders", engine).iloc[0]["n"]
    assert n > 90_000, f"Expected 90K+ orders, got {n}"


def test_all_tables_exist(engine):
    tables = pd.read_sql(
        "SELECT tablename FROM pg_tables WHERE schemaname='public'",
        engine)["tablename"].tolist()
    required = [
        "orders", "order_items", "customers", "products", "payments",
        "reviews", "sellers", "geolocation",
        "rfm_scores", "kmeans_clusters", "churn_predictions",
        "feature_importance", "review_sentiment", "sentiment_summary",
        "segment_insights", "data_quality_log", "quarantine",
    ]
    for t in required:
        assert t in tables, f"Table '{t}' missing from database"


def test_customer_unique_id_present(engine):
    n = pd.read_sql(
        "SELECT COUNT(*) AS n FROM orders WHERE customer_unique_id IS NULL",
        engine).iloc[0]["n"]
    assert n == 0, f"Found {n} NULL customer_unique_ids in orders"
