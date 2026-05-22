"""
Phase 4: RFM scoring + CLV + K-means (k=4) + cohort retention matrix.

Run:  python src/rfm_engine.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from sqlalchemy import create_engine, text

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config.config import (DATABASE_URL, EDA_CHARTS_DIR, EXPORTS_DIR,  # noqa: E402
                           N_CLUSTERS, RFM_QUINTILES)

EDA_DIR = ROOT / EDA_CHARTS_DIR
EXP_DIR = ROOT / EXPORTS_DIR
EDA_DIR.mkdir(parents=True, exist_ok=True)
EXP_DIR.mkdir(parents=True, exist_ok=True)


# ─── 1. Customer-level aggregation ────────────────────────────────────────
RFM_SQL = """
WITH ref_date AS (SELECT MAX(order_purchase_timestamp) AS ref FROM orders),
customer_orders AS (
    SELECT
        o.customer_unique_id,
        MAX(o.order_purchase_timestamp) AS last_order_date,
        MIN(o.order_purchase_timestamp) AS first_order_date,
        COUNT(DISTINCT o.order_id)      AS frequency,
        SUM(p.payment_value)            AS monetary
    FROM orders o
    JOIN payments p ON o.order_id = p.order_id
    WHERE o.customer_unique_id IS NOT NULL
    GROUP BY o.customer_unique_id
)
SELECT
    c.customer_unique_id,
    EXTRACT(DAY FROM (rd.ref - c.last_order_date))::INT                AS recency_days,
    c.frequency,
    c.monetary,
    c.first_order_date,
    c.last_order_date,
    EXTRACT(DAY FROM (c.last_order_date - c.first_order_date)) / 365.0 AS lifespan_years
FROM customer_orders c CROSS JOIN ref_date rd
"""

COHORT_SQL = """
WITH cohorts AS (
    SELECT customer_unique_id,
           DATE_TRUNC('month', MIN(order_purchase_timestamp)) AS cohort_month
    FROM orders WHERE customer_unique_id IS NOT NULL
    GROUP BY customer_unique_id
),
order_months AS (
    SELECT
        o.customer_unique_id,
        DATE_TRUNC('month', o.order_purchase_timestamp) AS order_month,
        c.cohort_month,
        EXTRACT(YEAR FROM AGE(DATE_TRUNC('month', o.order_purchase_timestamp), c.cohort_month)) * 12
        + EXTRACT(MONTH FROM AGE(DATE_TRUNC('month', o.order_purchase_timestamp), c.cohort_month)) AS months_since_first
    FROM orders o
    JOIN cohorts c USING (customer_unique_id)
)
SELECT cohort_month, months_since_first::INT AS months_since_first,
       COUNT(DISTINCT customer_unique_id) AS customers
FROM order_months
GROUP BY cohort_month, months_since_first
ORDER BY cohort_month, months_since_first
"""


def _compute_rfm(engine) -> pd.DataFrame:
    rfm = pd.read_sql(text(RFM_SQL), engine)
    rfm["monetary"] = rfm["monetary"].astype(float)

    # quintile scoring (1-5)
    rfm["r_score"] = pd.qcut(rfm["recency_days"], q=RFM_QUINTILES,
                             labels=list(range(RFM_QUINTILES, 0, -1)),
                             duplicates="drop").astype(int)
    try:
        rfm["f_score"] = pd.qcut(rfm["frequency"], q=RFM_QUINTILES,
                                 labels=list(range(1, RFM_QUINTILES + 1)),
                                 duplicates="drop").astype(int)
    except ValueError:
        rfm["f_score"] = pd.qcut(rfm["frequency"].rank(method="first"),
                                 q=RFM_QUINTILES,
                                 labels=list(range(1, RFM_QUINTILES + 1)),
                                 duplicates="drop").astype(int)
    rfm["m_score"] = pd.qcut(rfm["monetary"], q=RFM_QUINTILES,
                             labels=list(range(1, RFM_QUINTILES + 1)),
                             duplicates="drop").astype(int)

    rfm["rfm_composite"] = (rfm["r_score"] + rfm["f_score"] + rfm["m_score"]) / 3.0

    # CLV (simple lifetime model)
    rfm["avg_order_value"] = rfm["monetary"] / rfm["frequency"]
    rfm["lifespan_years"] = rfm["lifespan_years"].fillna(0.1).clip(lower=0.1)
    rfm["clv_estimate"] = (
        rfm["avg_order_value"] * rfm["frequency"] * rfm["lifespan_years"]
    )
    return rfm


def _cluster(rfm: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    feats = rfm[["r_score", "f_score", "m_score"]].astype(float).values
    scaler = StandardScaler()
    X = scaler.fit_transform(feats)

    km = KMeans(n_clusters=N_CLUSTERS, random_state=42, n_init=10)
    rfm["cluster_id"] = km.fit_predict(X)

    sil = silhouette_score(X, rfm["cluster_id"], sample_size=10_000, random_state=42)
    print(f"[rfm] silhouette (k={N_CLUSTERS}) = {sil:.4f}")
    (EDA_DIR / "silhouette_score.txt").write_text(
        f"K-means k={N_CLUSTERS}, silhouette score: {sil:.4f}\n"
    )
    return rfm, sil


def _label_clusters(rfm: pd.DataFrame) -> dict[int, str]:
    """Map cluster_id → semantic label based on R/F/M composite ranks."""
    profile = rfm.groupby("cluster_id").agg(
        r=("r_score", "mean"), f=("f_score", "mean"),
        m=("m_score", "mean"), comp=("rfm_composite", "mean")
    ).reset_index()

    ranked = profile.sort_values("comp", ascending=False).reset_index(drop=True)
    labels = ["Champions", "Loyal", "New Customers", "Hibernating"]
    return {int(row["cluster_id"]): labels[i] for i, row in ranked.iterrows()}


def _cluster_profiles(engine, rfm: pd.DataFrame, label_map: dict[int, str]) -> pd.DataFrame:
    # top categories per cluster
    top_cat_sql = """
        SELECT o.customer_unique_id, pr.product_category_name
        FROM orders o
        JOIN order_items oi ON oi.order_id = o.order_id
        JOIN products pr    ON pr.product_id = oi.product_id
        WHERE o.customer_unique_id IS NOT NULL
    """
    cats = pd.read_sql(top_cat_sql, engine)
    cats = cats.merge(rfm[["customer_unique_id", "cluster_id"]],
                      on="customer_unique_id", how="inner")
    top3 = (cats.groupby(["cluster_id", "product_category_name"])
            .size().reset_index(name="n"))

    def _top3(cid: int) -> str:
        sub = top3[top3["cluster_id"] == cid].nlargest(3, "n")
        return ", ".join(sub["product_category_name"].tolist())

    delivery = pd.read_sql("""
        SELECT customer_unique_id, AVG(delivery_days) AS avg_delivery_days
        FROM orders WHERE customer_unique_id IS NOT NULL AND delivery_days IS NOT NULL
        GROUP BY customer_unique_id
    """, engine)
    rfm = rfm.merge(delivery, on="customer_unique_id", how="left")

    rows = []
    for cid, grp in rfm.groupby("cluster_id"):
        rows.append({
            "cluster_id":          int(cid),
            "cluster_label":       label_map[int(cid)],
            "size":                int(len(grp)),
            "avg_recency":         float(grp["recency_days"].mean()),
            "avg_frequency":       float(grp["frequency"].mean()),
            "avg_monetary":        float(grp["monetary"].mean()),
            "churn_rate":          0.0,            # filled by churn phase
            "top_categories":      _top3(int(cid)),
            "avg_delivery_days":   float(grp["avg_delivery_days"].mean() or 0),
            "avg_sentiment_score": 0.0,            # filled by sentiment phase
        })
    return pd.DataFrame(rows).sort_values("cluster_id").reset_index(drop=True)


def _persist(engine, rfm: pd.DataFrame, clusters: pd.DataFrame) -> None:
    with engine.begin() as conn:
        conn.execute(text("TRUNCATE TABLE rfm_scores"))
        conn.execute(text("TRUNCATE TABLE kmeans_clusters CASCADE"))

    rfm_db = rfm[[
        "customer_unique_id", "recency_days", "frequency", "monetary",
        "r_score", "f_score", "m_score", "rfm_composite",
        "cluster_id", "clv_estimate",
    ]].copy()
    rfm_db["is_churn_risk"] = None
    rfm_db["churn_probability"] = None
    rfm_db.to_sql("rfm_scores", engine, if_exists="append",
                  index=False, chunksize=10_000)
    print(f"[rfm] rfm_scores: {len(rfm_db):,} rows")

    clusters.to_sql("kmeans_clusters", engine, if_exists="append", index=False)
    print(f"[rfm] kmeans_clusters: {len(clusters)} rows")


def _cohort_matrix(engine) -> pd.DataFrame:
    long = pd.read_sql(text(COHORT_SQL), engine)
    long["cohort_month"] = pd.to_datetime(long["cohort_month"]).dt.strftime("%Y-%m")
    pivot = long.pivot(index="cohort_month", columns="months_since_first",
                       values="customers").fillna(0).astype(int)
    sizes = pivot.iloc[:, 0].replace(0, np.nan)
    retention = pivot.div(sizes, axis=0)
    retention.to_csv(EXP_DIR / "cohort_retention.csv")
    print(f"[rfm] cohort matrix: {retention.shape[0]} cohorts x {retention.shape[1]} months")
    return retention


def _revenue_decomposition(engine) -> None:
    cat = pd.read_sql("""
        SELECT pr.product_category_name AS category,
               SUM(p.payment_value)::numeric(14,2)         AS revenue,
               COUNT(DISTINCT o.order_id)                   AS orders,
               (SUM(p.payment_value) / COUNT(DISTINCT o.order_id))::numeric(12,2) AS avg_order_value
        FROM orders o
        JOIN order_items oi ON oi.order_id = o.order_id
        JOIN products pr    ON pr.product_id = oi.product_id
        JOIN payments p     ON p.order_id    = o.order_id
        GROUP BY pr.product_category_name
        ORDER BY revenue DESC
        LIMIT 20
    """, engine)
    cat.to_csv(EXP_DIR / "revenue_by_category.csv", index=False)

    state = pd.read_sql("""
        SELECT c.customer_state AS state,
               SUM(p.payment_value)::numeric(14,2) AS revenue,
               COUNT(DISTINCT o.order_id)          AS orders
        FROM orders o
        JOIN customers c ON c.customer_id = o.customer_id
        JOIN payments  p ON p.order_id    = o.order_id
        GROUP BY c.customer_state ORDER BY revenue DESC
    """, engine)
    state.to_csv(EXP_DIR / "revenue_by_state.csv", index=False)

    sellers = pd.read_sql("""
        SELECT oi.seller_id,
               SUM(p.payment_value)::numeric(14,2) AS revenue
        FROM orders o
        JOIN order_items oi ON oi.order_id = o.order_id
        JOIN payments  p    ON p.order_id  = o.order_id
        GROUP BY oi.seller_id
        ORDER BY revenue DESC LIMIT 20
    """, engine)
    sellers.to_csv(EXP_DIR / "revenue_by_seller_top20.csv", index=False)

    print(f"[rfm] exported revenue CSVs: category({len(cat)}), state({len(state)}), seller({len(sellers)})")


def main() -> None:
    engine = create_engine(DATABASE_URL)

    rfm = _compute_rfm(engine)
    print(f"[rfm] customers scored: {len(rfm):,}")

    rfm, sil = _cluster(rfm)
    label_map = _label_clusters(rfm)
    print(f"[rfm] cluster labels: {label_map}")

    clusters = _cluster_profiles(engine, rfm, label_map)
    print(clusters[["cluster_id", "cluster_label", "size",
                    "avg_recency", "avg_frequency", "avg_monetary"]].to_string(index=False))

    _persist(engine, rfm, clusters)
    _cohort_matrix(engine)
    _revenue_decomposition(engine)

    # also export the customer RFM table for Power BI
    rfm_export = rfm[["customer_unique_id", "recency_days", "frequency",
                      "monetary", "r_score", "f_score", "m_score",
                      "rfm_composite", "cluster_id", "clv_estimate"]]
    rfm_export = rfm_export.merge(
        clusters[["cluster_id", "cluster_label"]], on="cluster_id"
    )
    rfm_export.to_csv(EXP_DIR / "customers_rfm.csv", index=False)
    clusters.to_csv(EXP_DIR / "cluster_profiles.csv", index=False)

    print("\n[rfm] done.")


if __name__ == "__main__":
    main()
