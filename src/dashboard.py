"""
Phase 9: Streamlit dashboard.

Run:  streamlit run src/dashboard.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
from sqlalchemy import create_engine

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config.config import (ANTHROPIC_MODEL, DATABASE_URL,  # noqa: E402
                           EDA_CHARTS_DIR)

EDA_DIR = ROOT / EDA_CHARTS_DIR

st.set_page_config(
    page_title="E-commerce RFM Analytics",
    page_icon="🛒",
    layout="wide",
)


@st.cache_resource
def get_engine():
    return create_engine(DATABASE_URL)


@st.cache_data(ttl=300)
def load_orders(_engine) -> pd.DataFrame:
    return pd.read_sql("""
        SELECT o.order_id, o.customer_unique_id, o.order_purchase_timestamp,
               o.delivery_days, c.customer_state
        FROM orders o JOIN customers c ON c.customer_id = o.customer_id
    """, _engine)


@st.cache_data(ttl=300)
def load_payments(_engine) -> pd.DataFrame:
    return pd.read_sql("SELECT order_id, payment_value FROM payments", _engine)


@st.cache_data(ttl=300)
def load_clusters(_engine) -> pd.DataFrame:
    return pd.read_sql(
        "SELECT * FROM kmeans_clusters ORDER BY cluster_id", _engine)


@st.cache_data(ttl=300)
def load_insights(_engine) -> pd.DataFrame:
    return pd.read_sql(
        "SELECT * FROM segment_insights ORDER BY segment_id", _engine)


@st.cache_data(ttl=300)
def load_rfm(_engine) -> pd.DataFrame:
    return pd.read_sql("""
        SELECT rs.customer_unique_id, rs.frequency, rs.monetary,
               rs.clv_estimate, rs.churn_probability, rs.cluster_id,
               kc.cluster_label
        FROM rfm_scores rs
        JOIN kmeans_clusters kc ON kc.cluster_id = rs.cluster_id
    """, _engine)


@st.cache_data(ttl=300)
def load_sentiment_summary(_engine) -> pd.DataFrame:
    return pd.read_sql("SELECT * FROM sentiment_summary", _engine)


@st.cache_data(ttl=300)
def load_category_revenue(_engine) -> pd.DataFrame:
    return pd.read_sql("""
        SELECT pr.product_category_name AS category,
               SUM(p.payment_value) AS revenue,
               COUNT(DISTINCT o.order_id) AS orders
        FROM orders o
        JOIN order_items oi ON oi.order_id = o.order_id
        JOIN products pr    ON pr.product_id = oi.product_id
        JOIN payments  p    ON p.order_id    = o.order_id
        GROUP BY pr.product_category_name
        ORDER BY revenue DESC
    """, _engine)


# ─── sidebar nav ──────────────────────────────────────────────────────────
st.sidebar.title("🛒 E-commerce Analytics")
page = st.sidebar.radio(
    "Page",
    ["📊 KPI Overview", "🎯 Customer Segments", "📈 Cohort Retention"],
)
st.sidebar.markdown("---")
st.sidebar.caption(f"AI insights model: `{ANTHROPIC_MODEL}`")


engine = get_engine()


# ─── PAGE 1: KPI Overview ────────────────────────────────────────────────
def page_kpi():
    st.title("📊 KPI Overview")

    orders = load_orders(engine)
    payments = load_payments(engine)
    cat_rev = load_category_revenue(engine)

    orders["order_purchase_timestamp"] = pd.to_datetime(
        orders["order_purchase_timestamp"])

    with st.sidebar:
        st.markdown("### Filters")
        min_d = orders["order_purchase_timestamp"].min().date()
        max_d = orders["order_purchase_timestamp"].max().date()
        date_range = st.slider("Date range",
                               min_value=min_d, max_value=max_d,
                               value=(min_d, max_d))
        cat_opts = cat_rev["category"].tolist()
        cat_sel = st.multiselect("Product categories",
                                 cat_opts, default=cat_opts[:10])
        state_opts = sorted(orders["customer_state"].dropna().unique())
        state_sel = st.multiselect("Customer states",
                                   state_opts, default=state_opts)

    mask = (orders["order_purchase_timestamp"].dt.date >= date_range[0]) & \
           (orders["order_purchase_timestamp"].dt.date <= date_range[1]) & \
           (orders["customer_state"].isin(state_sel))
    o = orders[mask]

    pay_filt = payments.merge(o[["order_id"]], on="order_id", how="inner")
    total_rev = float(pay_filt["payment_value"].sum())
    total_orders = int(o["order_id"].nunique())
    n_cust = int(o["customer_unique_id"].nunique())
    repeat_rate = float(o.groupby("customer_unique_id")["order_id"].nunique()
                         .gt(1).mean()) if n_cust else 0.0
    avg_deliv = float(o["delivery_days"].mean() or 0)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Revenue",           f"BRL {total_rev:,.0f}")
    c2.metric("Total Orders",            f"{total_orders:,}")
    c3.metric("Repeat Purchase Rate",    f"{repeat_rate:.1%}")
    c4.metric("Avg Delivery Time",       f"{avg_deliv:.1f} days")

    st.divider()
    left, right = st.columns(2)

    with left:
        st.subheader("Order Volume Over Time")
        ts = (o.set_index("order_purchase_timestamp")
                .resample("MS")["order_id"].nunique().reset_index())
        fig = px.line(ts, x="order_purchase_timestamp", y="order_id",
                      markers=True, labels={"order_id": "Orders",
                                            "order_purchase_timestamp": "Month"})
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Sentiment Mix")
        sent = load_sentiment_summary(engine)
        sent_cat = sent[sent["dimension"] == "category"]
        pos = int(sent_cat["positive_count"].sum())
        neg = int(sent_cat["negative_count"].sum())
        fig2 = px.pie(values=[pos, neg], names=["Positive", "Negative"],
                      color_discrete_sequence=["#4DAF4A", "#E41A1C"])
        st.plotly_chart(fig2, use_container_width=True)

    with right:
        st.subheader("Revenue by State (Top 10)")
        rev_state = (pay_filt.merge(o[["order_id", "customer_state"]], on="order_id")
                     .groupby("customer_state")["payment_value"].sum()
                     .reset_index().nlargest(10, "payment_value"))
        fig3 = px.bar(rev_state, x="customer_state", y="payment_value",
                      labels={"payment_value": "Revenue (BRL)",
                              "customer_state": "State"})
        st.plotly_chart(fig3, use_container_width=True)

        st.subheader("Top 10 Categories by Revenue")
        top_cat = cat_rev[cat_rev["category"].isin(cat_sel)].nlargest(10, "revenue")
        fig4 = px.bar(top_cat, x="revenue", y="category", orientation="h",
                      labels={"revenue": "Revenue (BRL)", "category": ""})
        fig4.update_yaxes(autorange="reversed")
        st.plotly_chart(fig4, use_container_width=True)


# ─── PAGE 2: Customer Segments ───────────────────────────────────────────
def page_segments():
    st.title("🎯 Customer Segments")
    clusters = load_clusters(engine)
    rfm = load_rfm(engine)
    insights = load_insights(engine)

    st.subheader("Segment Summary")
    show = clusters[["cluster_id", "cluster_label", "size",
                     "avg_recency", "avg_frequency", "avg_monetary",
                     "churn_rate", "avg_sentiment_score"]]
    st.dataframe(show.style.format({
        "avg_recency": "{:.1f}", "avg_frequency": "{:.2f}",
        "avg_monetary": "{:,.2f}", "churn_rate": "{:.2%}",
        "avg_sentiment_score": "{:.4f}",
    }), use_container_width=True)

    left, right = st.columns(2)
    with left:
        st.subheader("Cluster Scatter")
        fig = px.scatter(clusters, x="avg_monetary", y="avg_frequency",
                         size="size", color="cluster_label",
                         hover_name="cluster_label",
                         labels={"avg_monetary": "Avg Monetary (BRL)",
                                 "avg_frequency": "Avg Frequency"})
        st.plotly_chart(fig, use_container_width=True)
    with right:
        st.subheader("Churn Rate by Segment")
        fig = px.bar(clusters, x="cluster_label", y="churn_rate",
                     color="churn_rate", color_continuous_scale="RdYlGn_r",
                     labels={"churn_rate": "Churn Rate",
                             "cluster_label": "Segment"})
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("SHAP Feature Importance")
    shap_path = EDA_DIR / "shap_summary.png"
    if shap_path.exists():
        st.image(str(shap_path), use_container_width=True)
    else:
        st.info("shap_summary.png not generated yet — run src/churn_model.py")

    st.subheader(f"🤖 Strategic Recommendations ({ANTHROPIC_MODEL})")
    label_map = clusters.set_index("cluster_id")["cluster_label"].to_dict()
    for _, row in insights.iterrows():
        sid = int(row["segment_id"])
        with st.expander(f"Segment {sid}: {label_map.get(sid, '?')}"):
            st.write(row["insight_text"])
            st.caption(f"Generated: {row['generated_at']}")

    st.subheader("Top 25 Customers by CLV")
    top = rfm.nlargest(25, "clv_estimate")[
        ["customer_unique_id", "cluster_label", "frequency", "monetary",
         "clv_estimate", "churn_probability"]]

    def _flag(p):
        if pd.isna(p): return ""
        return "🔴 high risk" if p > 0.6 else ""

    top = top.copy()
    top["risk"] = top["churn_probability"].apply(_flag)
    st.dataframe(top.style.format({
        "monetary": "{:,.2f}", "clv_estimate": "{:,.2f}",
        "churn_probability": "{:.2%}",
    }), use_container_width=True)


# ─── PAGE 3: Cohort Retention ────────────────────────────────────────────
def page_cohort():
    st.title("📈 Cohort Retention")

    from config.config import EXPORTS_DIR
    csv = ROOT / EXPORTS_DIR / "cohort_retention.csv"
    if not csv.exists():
        st.warning("cohort_retention.csv not found — run src/rfm_engine.py")
        return

    df = pd.read_csv(csv, index_col=0).iloc[:, :13]
    fig = px.imshow(df.values * 100,
                    x=[str(c) for c in df.columns],
                    y=df.index.astype(str),
                    color_continuous_scale="YlGn", aspect="auto",
                    labels=dict(x="Months Since First", y="Cohort",
                                color="Retention %"))
    fig.update_layout(title="Monthly Cohort Retention (%)")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("CLV Distribution by Segment")
    rfm = load_rfm(engine)
    fig2 = px.box(rfm, x="cluster_label", y="clv_estimate",
                  log_y=True, color="cluster_label",
                  labels={"clv_estimate": "CLV (BRL, log)",
                          "cluster_label": "Segment"})
    st.plotly_chart(fig2, use_container_width=True)

    st.subheader("Revenue by Category (Top 15)")
    cat = load_category_revenue(engine).head(15)
    fig3 = px.bar(cat, x="revenue", y="category", orientation="h",
                  labels={"revenue": "Revenue (BRL)", "category": ""})
    fig3.update_yaxes(autorange="reversed")
    st.plotly_chart(fig3, use_container_width=True)

    st.subheader("Revenue by State")
    state_rev = pd.read_sql("""
        SELECT c.customer_state AS state, SUM(p.payment_value) AS revenue
        FROM orders o
        JOIN customers c ON c.customer_id = o.customer_id
        JOIN payments  p ON p.order_id    = o.order_id
        GROUP BY c.customer_state ORDER BY revenue DESC
    """, engine)
    fig4 = px.bar(state_rev, x="state", y="revenue",
                  labels={"revenue": "Revenue (BRL)", "state": "State"})
    st.plotly_chart(fig4, use_container_width=True)


# ─── route ────────────────────────────────────────────────────────────────
{
    "📊 KPI Overview":      page_kpi,
    "🎯 Customer Segments": page_segments,
    "📈 Cohort Retention":  page_cohort,
}[page]()
