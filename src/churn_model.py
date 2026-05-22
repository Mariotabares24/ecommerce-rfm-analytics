"""
Phase 5: XGBoost churn classifier + SHAP interpretability.

Label: repeat purchase within CHURN_WINDOW_DAYS (90) of first order.
       Customers whose first order is < 90 days before max(ref_date)
       are excluded for insufficient observation window.

Run:  python src/churn_model.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import classification_report, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sqlalchemy import create_engine, text
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config.config import (CHURN_WINDOW_DAYS, DATABASE_URL,  # noqa: E402
                           EDA_CHARTS_DIR, EXPORTS_DIR)

EDA_DIR = ROOT / EDA_CHARTS_DIR
EXP_DIR = ROOT / EXPORTS_DIR


# ─── 1. Build features + label ────────────────────────────────────────────
def _build_dataset(engine) -> tuple[pd.DataFrame, pd.Series, list[str], pd.Series]:
    df = pd.read_sql(text(f"""
        WITH ref_date AS (SELECT MAX(order_purchase_timestamp) AS ref FROM orders),
        customer_orders AS (
            SELECT
                o.customer_unique_id,
                MIN(o.order_purchase_timestamp) AS first_order,
                MAX(o.order_purchase_timestamp) AS last_order,
                COUNT(DISTINCT o.order_id)      AS order_count
            FROM orders o
            WHERE o.customer_unique_id IS NOT NULL
            GROUP BY o.customer_unique_id
        )
        SELECT
            co.customer_unique_id,
            co.first_order, co.last_order, co.order_count,
            EXTRACT(DAY FROM (rd.ref - co.first_order))::INT AS days_since_first,
            EXTRACT(DAY FROM (co.last_order - co.first_order))::INT AS lifespan_days
        FROM customer_orders co CROSS JOIN ref_date rd
    """), engine)

    rfm = pd.read_sql("""
        SELECT customer_unique_id, r_score, f_score, m_score,
               recency_days, monetary
        FROM rfm_scores
    """, engine)

    deliv = pd.read_sql("""
        SELECT o.customer_unique_id,
               AVG(o.delivery_days) AS avg_delivery_days
        FROM orders o
        WHERE o.customer_unique_id IS NOT NULL AND o.delivery_days IS NOT NULL
        GROUP BY o.customer_unique_id
    """, engine)

    revs = pd.read_sql("""
        SELECT o.customer_unique_id,
               AVG(r.review_score::float) AS avg_review_score
        FROM orders o
        JOIN reviews r ON r.order_id = o.order_id
        WHERE o.customer_unique_id IS NOT NULL
        GROUP BY o.customer_unique_id
    """, engine)

    cats = pd.read_sql("""
        SELECT o.customer_unique_id, pr.product_category_name, COUNT(*) AS n
        FROM orders o
        JOIN order_items oi ON oi.order_id = o.order_id
        JOIN products pr    ON pr.product_id = oi.product_id
        WHERE o.customer_unique_id IS NOT NULL
        GROUP BY o.customer_unique_id, pr.product_category_name
    """, engine)
    cats = cats.sort_values(["customer_unique_id", "n"], ascending=[True, False])
    top_cat = cats.drop_duplicates("customer_unique_id").rename(
        columns={"product_category_name": "top_category"})[["customer_unique_id", "top_category"]]

    pay = pd.read_sql("""
        SELECT o.customer_unique_id, p.payment_type, COUNT(*) AS n
        FROM orders o
        JOIN payments p ON p.order_id = o.order_id
        WHERE o.customer_unique_id IS NOT NULL
        GROUP BY o.customer_unique_id, p.payment_type
    """, engine)
    pay = pay.sort_values(["customer_unique_id", "n"], ascending=[True, False])
    primary_pay = pay.drop_duplicates("customer_unique_id").rename(
        columns={"payment_type": "primary_payment_type"})[["customer_unique_id", "primary_payment_type"]]

    df = (df.merge(rfm, on="customer_unique_id", how="inner")
            .merge(deliv,      on="customer_unique_id", how="left")
            .merge(revs,       on="customer_unique_id", how="left")
            .merge(top_cat,    on="customer_unique_id", how="left")
            .merge(primary_pay, on="customer_unique_id", how="left"))

    # label: 1 = retained (repeat order within 90 days of first), 0 = churned
    df["retained"] = ((df["order_count"] > 1) &
                      (df["lifespan_days"] <= CHURN_WINDOW_DAYS)).astype(int)
    # exclude customers with insufficient observation window
    eligible = df[df["days_since_first"] >= CHURN_WINDOW_DAYS].copy()
    print(f"[churn] eligible customers (obs >= {CHURN_WINDOW_DAYS}d): {len(eligible):,} "
          f"of {len(df):,}")

    # churn label = 1 - retained, so 1 = churned
    eligible["churn"] = 1 - eligible["retained"]

    # collapse top_category to top 10 + other
    top10_cats = eligible["top_category"].value_counts().nlargest(10).index
    eligible["top_category_enc"] = eligible["top_category"].where(
        eligible["top_category"].isin(top10_cats), "other"
    ).fillna("other")

    le_cat = LabelEncoder()
    eligible["top_category_enc"] = le_cat.fit_transform(eligible["top_category_enc"])

    eligible["primary_payment_type"] = eligible["primary_payment_type"].fillna("unknown")
    le_pay = LabelEncoder()
    eligible["primary_payment_type_enc"] = le_pay.fit_transform(
        eligible["primary_payment_type"])

    eligible["avg_order_value"] = eligible["monetary"] / eligible["order_count"]
    eligible["avg_delivery_days"] = eligible["avg_delivery_days"].fillna(
        eligible["avg_delivery_days"].median()
    )
    eligible["avg_review_score"] = eligible["avg_review_score"].fillna(
        eligible["avg_review_score"].median()
    )

    # Note: the master prompt's feature list included f_score, lifespan_days,
    # and avg_order_value, but those are direct components of the churn label
    # (retained := order_count > 1 AND lifespan_days <= CHURN_WINDOW_DAYS),
    # so including them leaks the label and produces AUC = 1.0. We drop them
    # and keep the rest of the spec's features. See docs/methodology.md.
    feature_cols = [
        "r_score", "m_score",
        "recency_days", "monetary",
        "avg_delivery_days", "avg_review_score",
        "top_category_enc", "primary_payment_type_enc",
        "days_since_first",
    ]
    X = eligible[feature_cols].astype(float)
    y = eligible["churn"].astype(int)
    ids = eligible["customer_unique_id"]

    n_ret = int((y == 0).sum()); n_chu = int((y == 1).sum())
    print(f"[churn] Retained={n_ret:,}  Churned={n_chu:,}  "
          f"Churn rate={n_chu / len(y):.2%}")

    return X, y, feature_cols, ids


def _train(X, y, feature_cols):
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=42)
    X_val, X_te, y_val, y_te = train_test_split(
        X_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=42)

    model = XGBClassifier(
        n_estimators=200, max_depth=5, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        eval_metric="logloss", random_state=42, n_jobs=-1,
    )
    model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)

    y_pred = model.predict(X_te)
    y_prob = model.predict_proba(X_te)[:, 1]
    auc = roc_auc_score(y_te, y_prob)
    report = classification_report(y_te, y_pred)
    print(f"[churn] Test AUC-ROC: {auc:.4f}")
    print(report)

    EDA_DIR.mkdir(parents=True, exist_ok=True)
    (EDA_DIR / "model_metrics.txt").write_text(
        f"XGBoost churn classifier\nTest AUC-ROC: {auc:.4f}\n\n{report}\n"
    )

    fpr, tpr, _ = roc_curve(y_te, y_prob)
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, label=f"XGBoost (AUC = {auc:.4f})",
             color="steelblue", lw=2)
    plt.plot([0, 1], [0, 1], "--", color="gray")
    plt.xlabel("False Positive Rate", fontsize=12)
    plt.ylabel("True Positive Rate", fontsize=12)
    plt.title("ROC Curve — Churn Prediction Model", fontsize=14)
    plt.legend()
    plt.tight_layout()
    plt.savefig(EDA_DIR / "roc_curve.png", dpi=150)
    plt.close()

    return model, X_tr, X_te, y_te, auc


def _shap(model, X_tr, X_te, feature_cols):
    bg = X_tr.sample(min(2_000, len(X_tr)), random_state=42)
    expl = shap.TreeExplainer(model, bg)
    sample = X_te.sample(min(2_000, len(X_te)), random_state=42)
    sv = expl(sample)

    shap.summary_plot(sv, sample, feature_names=feature_cols, show=False)
    plt.tight_layout()
    plt.savefig(EDA_DIR / "shap_summary.png", dpi=150, bbox_inches="tight")
    plt.close()

    imp = pd.DataFrame({
        "feature":   feature_cols,
        "importance": np.abs(sv.values).mean(axis=0),
    }).sort_values("importance", ascending=False).reset_index(drop=True)
    imp["rank"] = imp.index + 1
    print("[churn] top-5 SHAP features:")
    print(imp.head(5).to_string(index=False))
    return imp


def _persist(engine, model, X, y, ids, imp) -> None:
    probs = model.predict_proba(X)[:, 1]
    preds = (probs >= 0.5).astype(int)
    out = pd.DataFrame({
        "customer_unique_id": ids.values,
        "churn_probability":  probs,
        "predicted_churn":    preds.astype(bool),
        "model_version":      "xgboost_v1",
    })

    with engine.begin() as conn:
        conn.execute(text("TRUNCATE TABLE churn_predictions    RESTART IDENTITY"))
        conn.execute(text("TRUNCATE TABLE feature_importance   RESTART IDENTITY"))

    out.to_sql("churn_predictions", engine, if_exists="append",
               index=False, chunksize=10_000)
    print(f"[churn] churn_predictions: {len(out):,} rows")

    imp_db = imp.head(10).rename(
        columns={"feature": "feature_name", "importance": "shap_importance"}
    )[["feature_name", "shap_importance", "rank"]]
    imp_db.to_sql("feature_importance", engine, if_exists="append", index=False)
    print(f"[churn] feature_importance: top-10 rows persisted")

    # update rfm_scores with risk flags
    with engine.begin() as conn:
        conn.execute(text("""
            UPDATE rfm_scores rs
            SET churn_probability = cp.churn_probability,
                is_churn_risk     = cp.predicted_churn
            FROM churn_predictions cp
            WHERE rs.customer_unique_id = cp.customer_unique_id
        """))
        conn.execute(text("""
            UPDATE kmeans_clusters kc
            SET churn_rate = sub.rate
            FROM (
                SELECT cluster_id, AVG(CASE WHEN is_churn_risk THEN 1.0 ELSE 0.0 END) AS rate
                FROM rfm_scores
                WHERE is_churn_risk IS NOT NULL
                GROUP BY cluster_id
            ) sub
            WHERE kc.cluster_id = sub.cluster_id
        """))

    # also export for power bi
    out.to_csv(EXP_DIR / "churn_predictions.csv", index=False)


def main() -> None:
    engine = create_engine(DATABASE_URL)
    X, y, feature_cols, ids = _build_dataset(engine)
    model, X_tr, X_te, y_te, auc = _train(X, y, feature_cols)
    imp = _shap(model, X_tr, X_te, feature_cols)
    _persist(engine, model, X, y, ids, imp)
    print(f"\n[churn] done. AUC={auc:.4f}")


if __name__ == "__main__":
    main()
