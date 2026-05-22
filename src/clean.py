"""
Phase 3: Apply 10 cleaning rules in order. Each rule writes one
data_quality_log entry (records_affected may be 0). Bad records are
moved to the quarantine table where applicable.

Run:  python src/clean.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
from sqlalchemy import create_engine, text

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config.config import DATABASE_URL  # noqa: E402


def _log(conn, *, check_name, table_name, n, action, rationale) -> None:
    conn.execute(
        text("""
            INSERT INTO data_quality_log
                (check_name, table_name, records_affected, action_taken, rationale)
            VALUES (:c, :t, :n, :a, :r)
        """),
        dict(c=check_name, t=table_name, n=int(n), a=action, r=rationale),
    )


def _quarantine(conn, *, source_table, original_key, failure_reason, raw_data) -> None:
    conn.execute(
        text("""
            INSERT INTO quarantine
                (source_table, original_key, failure_reason, raw_data)
            VALUES (:s, :k, :f, CAST(:d AS JSONB))
        """),
        dict(s=source_table, k=str(original_key)[:100],
             f=failure_reason[:200], d=json.dumps(raw_data, default=str)),
    )


def _rule_1_null_purchase_ts(conn) -> None:
    bad = conn.execute(text("""
        SELECT order_id, customer_id, order_status
        FROM orders WHERE order_purchase_timestamp IS NULL
    """)).mappings().all()
    for row in bad:
        _quarantine(conn, source_table="orders", original_key=row["order_id"],
                    failure_reason="Null order_purchase_timestamp", raw_data=dict(row))
    if bad:
        ids = tuple(r["order_id"] for r in bad)
        conn.execute(text("DELETE FROM reviews     WHERE order_id IN :ids"), {"ids": ids})
        conn.execute(text("DELETE FROM payments    WHERE order_id IN :ids"), {"ids": ids})
        conn.execute(text("DELETE FROM order_items WHERE order_id IN :ids"), {"ids": ids})
        conn.execute(text("DELETE FROM orders      WHERE order_id IN :ids"), {"ids": ids})
    _log(conn, check_name="null_order_purchase_timestamp", table_name="orders",
         n=len(bad), action="quarantined",
         rationale="Cannot compute recency without purchase timestamp")


def _rule_2_canceled_orders(conn) -> None:
    rows = conn.execute(text("""
        SELECT order_id, customer_id, customer_unique_id, order_status,
               order_purchase_timestamp
        FROM orders WHERE order_status = 'canceled'
    """)).mappings().all()
    n = len(rows)
    for row in rows:
        _quarantine(conn, source_table="orders", original_key=row["order_id"],
                    failure_reason="order_status = canceled",
                    raw_data=dict(row))
    if rows:
        ids = tuple(r["order_id"] for r in rows)
        conn.execute(text("DELETE FROM reviews     WHERE order_id IN :ids"), {"ids": ids})
        conn.execute(text("DELETE FROM payments    WHERE order_id IN :ids"), {"ids": ids})
        conn.execute(text("DELETE FROM order_items WHERE order_id IN :ids"), {"ids": ids})
        conn.execute(text("DELETE FROM orders      WHERE order_id IN :ids"), {"ids": ids})
    _log(conn, check_name="canceled_orders", table_name="orders", n=n, action="excluded",
         rationale="Canceled orders excluded from RFM computation (preserved in quarantine)")


def _rule_3_negative_delivery(conn) -> None:
    res = conn.execute(text("""
        UPDATE orders SET delivery_days = NULL
        WHERE delivery_days < 0 RETURNING order_id
    """)).scalars().all()
    _log(conn, check_name="negative_delivery_days", table_name="orders",
         n=len(res), action="nullified",
         rationale="Negative delivery days are impossible — delivered before purchase")


def _rule_4_long_delivery(conn) -> None:
    n = conn.execute(text("""
        SELECT COUNT(*) FROM orders WHERE delivery_days > 365
    """)).scalar()
    _log(conn, check_name="delivery_days_gt_365", table_name="orders",
         n=int(n), action="flagged",
         rationale="Delivery > 365 days retained as outlier for analysis")


def _rule_5_nonpositive_payment(conn) -> None:
    bad = conn.execute(text("""
        SELECT payment_id, order_id, payment_type, payment_value
        FROM payments WHERE payment_value <= 0
    """)).mappings().all()
    for row in bad:
        _quarantine(conn, source_table="payments", original_key=row["payment_id"],
                    failure_reason="payment_value <= 0", raw_data=dict(row))
    if bad:
        ids = tuple(r["payment_id"] for r in bad)
        conn.execute(text("DELETE FROM payments WHERE payment_id IN :ids"), {"ids": ids})
    _log(conn, check_name="payment_value_le_zero", table_name="payments",
         n=len(bad), action="quarantined",
         rationale="Non-positive payment values are not analyzable revenue")


def _rule_6_duplicate_reviews(conn) -> None:
    # ingest already dedupes by review_id PK; check is defensive
    n = conn.execute(text("""
        SELECT COALESCE(SUM(c) - COUNT(*), 0) FROM (
            SELECT COUNT(*) AS c FROM reviews GROUP BY review_id
        ) sub
    """)).scalar()
    _log(conn, check_name="duplicate_review_ids", table_name="reviews",
         n=int(n or 0), action="deduplicated",
         rationale="Duplicate review_ids removed at ingest (PK enforces uniqueness)")


def _rule_7_null_customer_unique_id(conn) -> None:
    bad = conn.execute(text("""
        SELECT order_id, customer_id FROM orders WHERE customer_unique_id IS NULL
    """)).mappings().all()
    for row in bad:
        _quarantine(conn, source_table="orders", original_key=row["order_id"],
                    failure_reason="Null customer_unique_id", raw_data=dict(row))
    if bad:
        ids = tuple(r["order_id"] for r in bad)
        conn.execute(text("DELETE FROM reviews     WHERE order_id IN :ids"), {"ids": ids})
        conn.execute(text("DELETE FROM payments    WHERE order_id IN :ids"), {"ids": ids})
        conn.execute(text("DELETE FROM order_items WHERE order_id IN :ids"), {"ids": ids})
        conn.execute(text("DELETE FROM orders      WHERE order_id IN :ids"), {"ids": ids})
    _log(conn, check_name="null_customer_unique_id", table_name="orders",
         n=len(bad), action="quarantined",
         rationale="Cannot compute RFM without customer_unique_id")


def _rule_8_review_score_oor(conn) -> None:
    # CHECK constraint on reviews.review_score already enforces 1-5; defensive
    bad = conn.execute(text("""
        SELECT review_id, order_id, review_score
        FROM reviews WHERE review_score < 1 OR review_score > 5
    """)).mappings().all()
    for row in bad:
        _quarantine(conn, source_table="reviews", original_key=row["review_id"],
                    failure_reason="review_score outside 1-5", raw_data=dict(row))
    if bad:
        ids = tuple(r["review_id"] for r in bad)
        conn.execute(text("DELETE FROM reviews WHERE review_id IN :ids"), {"ids": ids})
    _log(conn, check_name="review_score_out_of_range", table_name="reviews",
         n=len(bad), action="quarantined",
         rationale="Review scores must be 1-5; CHECK constraint enforces at ingest")


def _rule_9_null_category(conn) -> None:
    res = conn.execute(text("""
        UPDATE products SET product_category_name = 'unknown_category'
        WHERE product_category_name IS NULL OR TRIM(product_category_name) = ''
        RETURNING product_id
    """)).scalars().all()
    _log(conn, check_name="null_product_category_name", table_name="products",
         n=len(res), action="imputed",
         rationale="NULL/blank category replaced with 'unknown_category' for grouping")


def _rule_10_negative_freight(conn) -> None:
    res = conn.execute(text("""
        UPDATE order_items SET freight_value = 0, item_total = price
        WHERE freight_value < 0 RETURNING order_item_id
    """)).scalars().all()
    _log(conn, check_name="negative_freight_value", table_name="order_items",
         n=len(res), action="corrected",
         rationale="Negative freight values set to 0 (data entry errors)")


def _summarize(conn) -> None:
    print("\n[clean] === DATA QUALITY LOG ===")
    rows = conn.execute(text("""
        SELECT check_name, table_name, records_affected, action_taken
        FROM data_quality_log ORDER BY log_id
    """)).mappings().all()
    for r in rows:
        print(f"  {r['check_name']:<32} {r['table_name']:<12} n={r['records_affected']:>6,}  {r['action_taken']}")
    print(f"\n[clean] {len(rows)} cleaning rules logged")

    print("\n[clean] === REMAINING ROW COUNTS ===")
    for t in ["orders", "order_items", "payments", "reviews",
              "customers", "products", "sellers"]:
        n = conn.execute(text(f"SELECT COUNT(*) FROM {t}")).scalar()
        print(f"  {t:<14} {n:>10,}")

    q = conn.execute(text("SELECT COUNT(*) FROM quarantine")).scalar()
    print(f"\n[clean] quarantine records: {q:,}")


def main() -> None:
    engine = create_engine(DATABASE_URL)
    with engine.begin() as conn:
        # idempotent reruns: clear DQ tables
        conn.execute(text("TRUNCATE TABLE data_quality_log RESTART IDENTITY"))
        conn.execute(text("TRUNCATE TABLE quarantine        RESTART IDENTITY"))

        _rule_1_null_purchase_ts(conn)
        _rule_2_canceled_orders(conn)
        _rule_3_negative_delivery(conn)
        _rule_4_long_delivery(conn)
        _rule_5_nonpositive_payment(conn)
        _rule_6_duplicate_reviews(conn)
        _rule_7_null_customer_unique_id(conn)
        _rule_8_review_score_oor(conn)
        _rule_9_null_category(conn)
        _rule_10_negative_freight(conn)

        _summarize(conn)

    print("\n[clean] done.")


if __name__ == "__main__":
    main()
