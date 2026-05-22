"""
Phase 6: DistilBERT sentiment on review comments + summary aggregates.

Model: distilbert-base-uncased-finetuned-sst-2-english (English SST-2).
Note: Olist reviews are mostly Portuguese — this is a known caveat
documented in docs/methodology.md. Output is still useful as a noisy
proxy correlated with review_score and delivery delay.

Run:  python src/sentiment_nlp.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sqlalchemy import create_engine, text

os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from transformers import pipeline  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config.config import DATABASE_URL, EDA_CHARTS_DIR, EXPORTS_DIR  # noqa: E402

EDA_DIR = ROOT / EDA_CHARTS_DIR
EXP_DIR = ROOT / EXPORTS_DIR
EDA_DIR.mkdir(parents=True, exist_ok=True)
EXP_DIR.mkdir(parents=True, exist_ok=True)


REVIEW_SQL = """
SELECT
    r.review_id,
    r.order_id,
    r.review_score,
    r.review_comment_message,
    pr.product_category_name,
    o.delivery_days,
    oi.seller_id
FROM reviews r
JOIN orders o      ON r.order_id    = o.order_id
JOIN order_items oi ON oi.order_id   = o.order_id
JOIN products pr    ON pr.product_id = oi.product_id
WHERE r.review_comment_message IS NOT NULL
  AND TRIM(r.review_comment_message) != ''
"""


def _delivery_band(days: float) -> str:
    if pd.isna(days): return "unknown"
    if days <= 3:     return "0-3 days"
    if days <= 7:     return "4-7 days"
    if days <= 14:    return "8-14 days"
    if days <= 30:    return "15-30 days"
    return "31+ days"


def _run_sentiment(reviews: pd.DataFrame) -> pd.DataFrame:
    print(f"[nlp] loading DistilBERT (SST-2)...")
    pipe = pipeline(
        "sentiment-analysis",
        model="distilbert-base-uncased-finetuned-sst-2-english",
        truncation=True, max_length=512, device=-1,
    )

    # dedupe by review_id to avoid scoring the same review twice
    # (joins above expand reviews x items)
    uniq = reviews.drop_duplicates("review_id").reset_index(drop=True)
    print(f"[nlp] unique reviews to score: {len(uniq):,}")

    labels: list[str] = []
    scores: list[float] = []
    batch = 32
    texts = uniq["review_comment_message"].astype(str).tolist()
    for i in range(0, len(texts), batch):
        out = pipe(texts[i:i + batch])
        labels.extend(o["label"] for o in out)
        scores.extend(float(o["score"]) for o in out)
        if i % 2000 == 0 and i > 0:
            print(f"[nlp]   {i}/{len(texts)}")

    uniq["sentiment_label"] = labels
    uniq["sentiment_score"] = scores
    return uniq


def _correlation(uniq: pd.DataFrame) -> tuple[float, float]:
    uniq = uniq.copy()
    uniq["neg_flag"] = (uniq["sentiment_label"] == "NEGATIVE").astype(int)
    mask = uniq["delivery_days"].notna()
    r, p = pearsonr(uniq.loc[mask, "delivery_days"].astype(float),
                    uniq.loc[mask, "neg_flag"].astype(float))
    print(f"[nlp] Pearson r (delivery_days vs NEG sentiment): {r:.4f}  p={p:.3e}")
    (EDA_DIR / "sentiment_correlation.txt").write_text(
        f"Pearson r = {r:.4f}\np-value   = {p:.3e}\nn         = {int(mask.sum())}\n"
    )

    plt.figure(figsize=(10, 7))
    pos = uniq[uniq["sentiment_label"] == "POSITIVE"]
    neg = uniq[uniq["sentiment_label"] == "NEGATIVE"]
    sample_pos = pos.sample(min(4_000, len(pos)), random_state=42)
    sample_neg = neg.sample(min(4_000, len(neg)), random_state=42)
    plt.scatter(sample_pos["delivery_days"], sample_pos["sentiment_score"],
                s=8, alpha=0.4, color="steelblue", label="POSITIVE")
    plt.scatter(sample_neg["delivery_days"], -sample_neg["sentiment_score"],
                s=8, alpha=0.4, color="tomato", label="NEGATIVE")
    plt.axhline(0, color="black", linewidth=0.5)
    plt.xlabel("Delivery days", fontsize=12)
    plt.ylabel("Signed sentiment score", fontsize=12)
    plt.title("Sentiment Score vs. Delivery Time", fontsize=14)
    plt.annotate(f"Pearson r = {r:.3f}", xy=(0.02, 0.95), xycoords="axes fraction",
                 fontsize=12, bbox=dict(boxstyle="round", facecolor="white", alpha=0.8))
    plt.legend()
    plt.tight_layout()
    plt.savefig(EDA_DIR / "sentiment_vs_delivery.png", dpi=150)
    plt.close()
    return r, p


def _summaries(engine, uniq: pd.DataFrame) -> None:
    rows = []

    # by category
    by_cat = uniq.groupby("product_category_name").agg(
        positive_count=("sentiment_label", lambda s: int((s == "POSITIVE").sum())),
        negative_count=("sentiment_label", lambda s: int((s == "NEGATIVE").sum())),
        avg_sentiment_score=("sentiment_score", "mean"),
        avg_delivery_days=("delivery_days", "mean"),
    ).reset_index()
    by_cat["positive_pct"] = by_cat["positive_count"] / (
        by_cat["positive_count"] + by_cat["negative_count"]).replace(0, np.nan)
    for _, r in by_cat.iterrows():
        rows.append(dict(dimension="category",
                         dimension_value=str(r["product_category_name"])[:100],
                         positive_count=int(r["positive_count"]),
                         negative_count=int(r["negative_count"]),
                         positive_pct=float(r["positive_pct"] or 0),
                         avg_sentiment_score=float(r["avg_sentiment_score"]),
                         avg_delivery_days=float(r["avg_delivery_days"] or 0)))

    # by seller (top 50 by volume)
    by_sel = uniq.groupby("seller_id").agg(
        positive_count=("sentiment_label", lambda s: int((s == "POSITIVE").sum())),
        negative_count=("sentiment_label", lambda s: int((s == "NEGATIVE").sum())),
        avg_sentiment_score=("sentiment_score", "mean"),
        avg_delivery_days=("delivery_days", "mean"),
    ).reset_index()
    by_sel["volume"] = by_sel["positive_count"] + by_sel["negative_count"]
    by_sel = by_sel.nlargest(50, "volume")
    by_sel["positive_pct"] = by_sel["positive_count"] / by_sel["volume"].replace(0, np.nan)
    for _, r in by_sel.iterrows():
        rows.append(dict(dimension="seller",
                         dimension_value=str(r["seller_id"])[:100],
                         positive_count=int(r["positive_count"]),
                         negative_count=int(r["negative_count"]),
                         positive_pct=float(r["positive_pct"] or 0),
                         avg_sentiment_score=float(r["avg_sentiment_score"]),
                         avg_delivery_days=float(r["avg_delivery_days"] or 0)))

    # by delivery band
    uniq["delivery_band"] = uniq["delivery_days"].apply(_delivery_band)
    by_band = uniq.groupby("delivery_band").agg(
        positive_count=("sentiment_label", lambda s: int((s == "POSITIVE").sum())),
        negative_count=("sentiment_label", lambda s: int((s == "NEGATIVE").sum())),
        avg_sentiment_score=("sentiment_score", "mean"),
        avg_delivery_days=("delivery_days", "mean"),
    ).reset_index()
    by_band["positive_pct"] = by_band["positive_count"] / (
        by_band["positive_count"] + by_band["negative_count"]).replace(0, np.nan)
    for _, r in by_band.iterrows():
        rows.append(dict(dimension="delivery_band",
                         dimension_value=str(r["delivery_band"]),
                         positive_count=int(r["positive_count"]),
                         negative_count=int(r["negative_count"]),
                         positive_pct=float(r["positive_pct"] or 0),
                         avg_sentiment_score=float(r["avg_sentiment_score"]),
                         avg_delivery_days=float(r["avg_delivery_days"] or 0)))

    df = pd.DataFrame(rows)
    with engine.begin() as conn:
        conn.execute(text("TRUNCATE TABLE sentiment_summary RESTART IDENTITY"))
    df.to_sql("sentiment_summary", engine, if_exists="append", index=False)
    df.to_csv(EXP_DIR / "sentiment_summary.csv", index=False)
    print(f"[nlp] sentiment_summary: {len(df)} rows")


def _persist_reviews(engine, uniq: pd.DataFrame) -> None:
    out = uniq[["review_id", "order_id", "sentiment_label", "sentiment_score",
                "product_category_name", "delivery_days", "review_score"]].copy()
    with engine.begin() as conn:
        conn.execute(text("TRUNCATE TABLE review_sentiment RESTART IDENTITY"))
    out.to_sql("review_sentiment", engine, if_exists="append",
               index=False, chunksize=10_000)
    print(f"[nlp] review_sentiment: {len(out):,} rows")


def _update_cluster_sentiment(engine) -> None:
    with engine.begin() as conn:
        conn.execute(text("""
            UPDATE kmeans_clusters kc
            SET avg_sentiment_score = sub.s
            FROM (
                SELECT rs.cluster_id, AVG(rsm.sentiment_score) AS s
                FROM rfm_scores rs
                JOIN orders o ON o.customer_unique_id = rs.customer_unique_id
                JOIN review_sentiment rsm ON rsm.order_id = o.order_id
                GROUP BY rs.cluster_id
            ) sub
            WHERE kc.cluster_id = sub.cluster_id
        """))
    print("[nlp] updated kmeans_clusters.avg_sentiment_score")


def main() -> None:
    engine = create_engine(DATABASE_URL)
    reviews = pd.read_sql(text(REVIEW_SQL), engine)
    print(f"[nlp] reviews with comments (joined rows): {len(reviews):,}")
    if reviews.empty:
        print("[nlp] no reviews to score - aborting.")
        return

    uniq = _run_sentiment(reviews)
    _persist_reviews(engine, uniq)
    _correlation(uniq)
    _summaries(engine, uniq)
    _update_cluster_sentiment(engine)
    print("\n[nlp] done.")


if __name__ == "__main__":
    main()
