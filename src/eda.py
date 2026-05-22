"""
Phase 8: Save 11 EDA charts to reports/eda_charts/.

Standardized style: seaborn whitegrid, 10x7, DPI 150, title + axis labels,
source note "Source: Olist Brazilian E-Commerce Dataset".

Some charts (roc_curve.png, shap_summary.png, sentiment_vs_delivery.png)
are produced upstream in their phases; this script writes the rest.

Run:  python src/eda.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import seaborn as sns
from sqlalchemy import create_engine

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config.config import DATABASE_URL, EDA_CHARTS_DIR, EXPORTS_DIR  # noqa: E402

EDA = ROOT / EDA_CHARTS_DIR
EXP = ROOT / EXPORTS_DIR
EDA.mkdir(parents=True, exist_ok=True)

sns.set_style("whitegrid")
SOURCE = "Source: Olist Brazilian E-Commerce Dataset"


def _src(ax) -> None:
    ax.text(0.99, -0.12, SOURCE, transform=ax.transAxes,
            ha="right", fontsize=8, style="italic", color="gray")


def chart_rfm_distribution(engine) -> None:
    df = pd.read_sql("SELECT r_score, f_score, m_score FROM rfm_scores", engine)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, col, color in zip(axes,
                              ["r_score", "f_score", "m_score"],
                              ["#5B7DB1", "#5B7DB1", "#5B7DB1"]):
        sns.countplot(x=col, data=df, ax=ax, color=color)
        ax.set_title(col.upper())
        ax.set_xlabel("Score (1–5)")
        ax.set_ylabel("Customers")
    fig.suptitle("RFM Score Distributions", fontsize=14)
    _src(axes[-1])
    plt.tight_layout()
    plt.savefig(EDA / "rfm_distribution.png", dpi=150)
    plt.close()
    print("[eda] rfm_distribution.png")


def chart_cluster_profiles(engine) -> None:
    df = pd.read_sql("""
        SELECT cluster_id, cluster_label, avg_recency, avg_frequency, avg_monetary
        FROM kmeans_clusters ORDER BY cluster_id
    """, engine)
    fig, axes = plt.subplots(1, 3, figsize=(16, 6))
    colors = sns.color_palette("Set2", n_colors=len(df))
    labels = [f"{r['cluster_id']}: {r['cluster_label']}" for _, r in df.iterrows()]
    for ax, col, title in zip(
            axes,
            ["avg_recency", "avg_frequency", "avg_monetary"],
            ["Recency (days)", "Frequency (orders)", "Monetary (BRL)"]):
        ax.bar(labels, df[col], color=colors)
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=20)
    fig.suptitle(f"K-Means Customer Segment Profiles (k={len(df)})", fontsize=14)
    _src(axes[-1])
    plt.tight_layout()
    plt.savefig(EDA / "cluster_profiles.png", dpi=150)
    plt.close()
    print("[eda] cluster_profiles.png")


def chart_clv_by_segment(engine) -> None:
    df = pd.read_sql("""
        SELECT kc.cluster_label, AVG(rs.clv_estimate) AS avg_clv
        FROM rfm_scores rs
        JOIN kmeans_clusters kc ON kc.cluster_id = rs.cluster_id
        GROUP BY kc.cluster_label
        ORDER BY avg_clv DESC
    """, engine)
    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(df["cluster_label"], df["avg_clv"], color="#4C72B0")
    for b, v in zip(bars, df["avg_clv"]):
        ax.text(v, b.get_y() + b.get_height() / 2,
                f" {v:,.0f}", va="center", fontsize=10)
    ax.set_xlabel("Avg CLV (BRL)")
    ax.set_title("Estimated CLV by Customer Segment", fontsize=14)
    _src(ax)
    plt.tight_layout()
    plt.savefig(EDA / "clv_by_segment.png", dpi=150)
    plt.close()
    print("[eda] clv_by_segment.png")


def chart_churn_by_segment(engine) -> None:
    df = pd.read_sql("""
        SELECT cluster_label, churn_rate
        FROM kmeans_clusters ORDER BY cluster_id
    """, engine)
    def color(rate: float) -> str:
        if rate < 0.30: return "#4DAF4A"
        if rate < 0.60: return "#FF7F00"
        return "#E41A1C"
    colors = [color(r) for r in df["churn_rate"]]

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(df["cluster_label"], df["churn_rate"] * 100, color=colors)
    for b, v in zip(bars, df["churn_rate"] * 100):
        ax.text(b.get_x() + b.get_width() / 2, v,
                f"{v:.1f}%", ha="center", va="bottom", fontsize=10)
    ax.axhline(50, color="gray", linestyle="--", linewidth=1)
    ax.set_ylabel("Churn Rate (%)")
    ax.set_title("Churn Rate by Customer Segment", fontsize=14)
    _src(ax)
    plt.tight_layout()
    plt.savefig(EDA / "churn_by_segment.png", dpi=150)
    plt.close()
    print("[eda] churn_by_segment.png")


def chart_revenue_by_category(engine) -> None:
    df = pd.read_sql("""
        SELECT pr.product_category_name AS category,
               SUM(p.payment_value) AS revenue
        FROM orders o
        JOIN order_items oi ON oi.order_id = o.order_id
        JOIN products pr    ON pr.product_id = oi.product_id
        JOIN payments p     ON p.order_id    = o.order_id
        GROUP BY pr.product_category_name
        ORDER BY revenue DESC LIMIT 20
    """, engine).iloc[::-1]
    fig, ax = plt.subplots(figsize=(11, 9))
    ax.barh(df["category"], df["revenue"] / 1000, color="#4C72B0")
    ax.set_xlabel("Revenue (BRL, thousands)")
    ax.set_title("Revenue by Product Category (Top 20)", fontsize=14)
    _src(ax)
    plt.tight_layout()
    plt.savefig(EDA / "revenue_by_category.png", dpi=150)
    plt.close()
    print("[eda] revenue_by_category.png")


def chart_geographic_orders(engine) -> None:
    df = pd.read_sql("""
        SELECT c.customer_state AS state, COUNT(DISTINCT o.order_id) AS orders
        FROM orders o JOIN customers c ON c.customer_id = o.customer_id
        GROUP BY c.customer_state ORDER BY orders DESC
    """, engine)
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar(df["state"], df["orders"], color="#4C72B0")
    ax.set_xlabel("Brazilian State")
    ax.set_ylabel("Orders")
    ax.set_title("Order Distribution by Brazilian State", fontsize=14)
    _src(ax)
    plt.tight_layout()
    plt.savefig(EDA / "geographic_orders.png", dpi=150)
    plt.close()

    try:
        fig2 = px.bar(df, x="state", y="orders",
                      title="Order Distribution by Brazilian State",
                      color="orders", color_continuous_scale="Blues")
        fig2.write_html(EDA / "geographic_orders.html")
    except Exception as e:
        print(f"[eda] geographic_orders.html skipped: {e}")
    print("[eda] geographic_orders.png + .html")


def chart_cohort_retention_heatmap() -> None:
    csv = EXP / "cohort_retention.csv"
    if not csv.exists():
        print("[eda] cohort_retention.csv missing - skip heatmap")
        return
    df = pd.read_csv(csv, index_col=0)
    df = df.iloc[:, :13]  # first 12 months + cohort month
    fig, ax = plt.subplots(figsize=(13, 9))
    sns.heatmap(df * 100, annot=True, fmt=".1f", cmap="YlGn",
                cbar_kws={"label": "Retention %"}, ax=ax,
                annot_kws={"size": 7})
    ax.set_xlabel("Months Since First Order")
    ax.set_ylabel("Cohort Month")
    ax.set_title("Monthly Cohort Retention Matrix", fontsize=14)
    _src(ax)
    plt.tight_layout()
    plt.savefig(EDA / "cohort_retention_heatmap.png", dpi=150)
    plt.close()
    print("[eda] cohort_retention_heatmap.png")


def chart_review_score_sentiment(engine) -> None:
    df = pd.read_sql("""
        SELECT review_score, sentiment_label, COUNT(*) AS n
        FROM review_sentiment GROUP BY review_score, sentiment_label
        ORDER BY review_score
    """, engine)
    pivot = df.pivot(index="review_score", columns="sentiment_label",
                     values="n").fillna(0)
    pivot_pct = pivot.div(pivot.sum(axis=1), axis=0) * 100

    fig, ax = plt.subplots(figsize=(10, 6))
    pivot_pct.plot(kind="bar", stacked=False, ax=ax,
                   color={"POSITIVE": "#4DAF4A", "NEGATIVE": "#E41A1C"})
    ax.set_xlabel("Review Score (1–5)")
    ax.set_ylabel("% of reviews")
    ax.set_title("Sentiment Breakdown by Review Score", fontsize=14)
    ax.legend(title="Sentiment")
    _src(ax)
    plt.tight_layout()
    plt.savefig(EDA / "review_score_sentiment.png", dpi=150)
    plt.close()
    print("[eda] review_score_sentiment.png")


def main() -> None:
    engine = create_engine(DATABASE_URL)
    chart_rfm_distribution(engine)
    chart_cluster_profiles(engine)
    chart_clv_by_segment(engine)
    chart_churn_by_segment(engine)
    chart_revenue_by_category(engine)
    chart_geographic_orders(engine)
    chart_cohort_retention_heatmap()
    chart_review_score_sentiment(engine)
    # roc_curve.png, shap_summary.png, sentiment_vs_delivery.png already
    # written by the churn and nlp phases.
    print("\n[eda] done. chart suite present in reports/eda_charts/")


if __name__ == "__main__":
    main()
