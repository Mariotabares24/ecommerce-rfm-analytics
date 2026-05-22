"""
Phase 2: Ingest 8 Olist CSV tables into PostgreSQL.

Run:  python src/ingest.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd
from sqlalchemy import create_engine, text

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config.config import DATABASE_URL, RAW_DATA_DIR  # noqa: E402


RAW = ROOT / RAW_DATA_DIR


def _truncate_all(engine) -> None:
    """Clear raw + derived tables so reruns are idempotent."""
    tables = [
        "review_sentiment", "sentiment_summary", "segment_insights",
        "feature_importance", "churn_predictions", "kmeans_clusters",
        "rfm_scores", "data_quality_log", "quarantine",
        "reviews", "payments", "order_items", "orders",
        "products", "sellers", "customers", "geolocation",
    ]
    with engine.begin() as conn:
        for t in tables:
            conn.execute(text(f"TRUNCATE TABLE {t} RESTART IDENTITY CASCADE"))
    print(f"[ingest] truncated {len(tables)} tables")


def _load_customers(engine) -> pd.DataFrame:
    df = pd.read_csv(RAW / "olist_customers_dataset.csv")
    df = df.drop_duplicates(subset=["customer_id"])
    df.to_sql("customers", engine, if_exists="append", index=False)
    print(f"[ingest] customers: {len(df):,} rows")
    return df[["customer_id", "customer_unique_id"]]


def _load_sellers(engine) -> None:
    df = pd.read_csv(RAW / "olist_sellers_dataset.csv")
    df = df.drop_duplicates(subset=["seller_id"])
    df.to_sql("sellers", engine, if_exists="append", index=False)
    print(f"[ingest] sellers: {len(df):,} rows")


def _load_products(engine) -> None:
    df = pd.read_csv(RAW / "olist_products_dataset.csv")
    keep = ["product_id", "product_category_name",
            "product_weight_g", "product_length_cm"]
    df = df[keep].dropna(subset=["product_id"]).drop_duplicates(subset=["product_id"])
    for col in ("product_weight_g", "product_length_cm"):
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")
    df.to_sql("products", engine, if_exists="append", index=False)
    print(f"[ingest] products: {len(df):,} rows")


def _load_geolocation(engine) -> None:
    df = pd.read_csv(RAW / "olist_geolocation_dataset.csv")
    df.to_sql("geolocation", engine, if_exists="append", index=False, chunksize=10_000)
    print(f"[ingest] geolocation: {len(df):,} rows")


def _load_orders(engine, customer_lookup: pd.DataFrame) -> None:
    df = pd.read_csv(
        RAW / "olist_orders_dataset.csv",
        parse_dates=[
            "order_purchase_timestamp",
            "order_approved_at",
            "order_delivered_carrier_date",
            "order_delivered_customer_date",
            "order_estimated_delivery_date",
        ],
    )
    df = df.drop_duplicates(subset=["order_id"])

    df = df.merge(customer_lookup, on="customer_id", how="left")

    delivered = df["order_delivered_customer_date"]
    purchased = df["order_purchase_timestamp"]
    estimated = df["order_estimated_delivery_date"]

    df["delivery_days"] = (delivered - purchased).dt.total_seconds() / 86400.0
    df["delivery_delay_days"] = (delivered - estimated).dt.total_seconds() / 86400.0

    keep = [
        "order_id", "customer_id", "customer_unique_id", "order_status",
        "order_purchase_timestamp", "order_delivered_customer_date",
        "order_estimated_delivery_date", "delivery_days", "delivery_delay_days",
    ]
    df = df[keep]
    df.to_sql("orders", engine, if_exists="append", index=False, chunksize=10_000)
    print(f"[ingest] orders: {len(df):,} rows")


def _load_order_items(engine) -> None:
    df = pd.read_csv(RAW / "olist_order_items_dataset.csv")
    df["item_total"] = df["price"] + df["freight_value"]
    keep = ["order_id", "product_id", "seller_id", "price", "freight_value", "item_total"]
    df = df[keep]
    df.to_sql("order_items", engine, if_exists="append", index=False, chunksize=10_000)
    print(f"[ingest] order_items: {len(df):,} rows")


def _load_payments(engine) -> None:
    df = pd.read_csv(RAW / "olist_order_payments_dataset.csv")
    before = len(df)
    df = df[df["payment_value"].notna() & (df["payment_value"] > 0)]
    keep = ["order_id", "payment_type", "payment_installments", "payment_value"]
    df = df[keep]
    df.to_sql("payments", engine, if_exists="append", index=False, chunksize=10_000)
    print(f"[ingest] payments: {len(df):,} rows  (dropped {before - len(df):,} null/zero)")


def _load_reviews(engine) -> None:
    df = pd.read_csv(
        RAW / "olist_order_reviews_dataset.csv",
        parse_dates=["review_creation_date", "review_answer_timestamp"],
    )
    df = df.drop_duplicates(subset=["review_id"])
    keep = ["review_id", "order_id", "review_score",
            "review_comment_message", "review_creation_date"]
    df = df[keep]
    df.to_sql("reviews", engine, if_exists="append", index=False, chunksize=10_000)
    print(f"[ingest] reviews: {len(df):,} rows")


def _verify(engine) -> None:
    with engine.connect() as conn:
        row_counts = {}
        for t in ["customers", "sellers", "products", "geolocation",
                  "orders", "order_items", "payments", "reviews"]:
            row_counts[t] = conn.execute(text(f"SELECT COUNT(*) FROM {t}")).scalar()

        uniq = conn.execute(
            text("SELECT COUNT(DISTINCT customer_unique_id) FROM orders")
        ).scalar()

        orphan_items = conn.execute(text("""
            SELECT COUNT(*) FROM order_items oi
            LEFT JOIN orders o ON oi.order_id = o.order_id
            WHERE o.order_id IS NULL
        """)).scalar()
        orphan_payments = conn.execute(text("""
            SELECT COUNT(*) FROM payments p
            LEFT JOIN orders o ON p.order_id = o.order_id
            WHERE o.order_id IS NULL
        """)).scalar()
        orphan_reviews = conn.execute(text("""
            SELECT COUNT(*) FROM reviews r
            LEFT JOIN orders o ON r.order_id = o.order_id
            WHERE o.order_id IS NULL
        """)).scalar()

    print("\n[ingest] === ROW COUNTS ===")
    for t, n in row_counts.items():
        print(f"  {t:<14} {n:>10,}")
    print(f"\n[ingest] distinct customer_unique_id in orders: {uniq:,}")
    print(f"[ingest] orphan order_items: {orphan_items:,}")
    print(f"[ingest] orphan payments:    {orphan_payments:,}")
    print(f"[ingest] orphan reviews:     {orphan_reviews:,}")


def main() -> None:
    if not RAW.exists():
        raise SystemExit(f"Missing raw data dir: {RAW}")
    engine = create_engine(DATABASE_URL)

    _truncate_all(engine)
    customer_lookup = _load_customers(engine)
    _load_sellers(engine)
    _load_products(engine)
    _load_geolocation(engine)
    _load_orders(engine, customer_lookup)
    _load_order_items(engine)
    _load_payments(engine)
    _load_reviews(engine)
    _verify(engine)
    print("\n[ingest] done.")


if __name__ == "__main__":
    main()
