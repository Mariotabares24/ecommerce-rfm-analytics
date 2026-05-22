# Methodology

## 1. RFM Quintile Scoring
Each customer is assigned three integer scores 1–5:
- **R (recency)**, inverted; lower recency_days → higher score (more recent = better).
- **F (frequency)**, distinct order count, normal direction.
- **M (monetary)**, sum of payment_value, normal direction.

Implementation uses `pd.qcut(q=5, duplicates='drop')`. When `frequency` is too discrete (the long tail of single-order customers makes most quintile edges collide), a rank-tiebreaker (`Series.rank(method='first')`) is applied before binning.

The **composite** is the unweighted arithmetic mean `(R + F + M) / 3`.

## 2. CLV
The estimate is:

```
CLV = (monetary / frequency) · frequency · lifespan_years
```

`lifespan_years` is the gap between a customer's first and last order, floor-clipped at 0.1 to keep single-order customers measurable.

This is intentionally a non-discounted lifetime model, it mirrors **discounted cash flow** intuition from corporate finance, treating each customer as a revenue stream whose present value is approximated by order size × cadence × duration. Discounting could be added trivially via `(1 - exp(-r·t))/r` but is out of scope here.

## 3. K-Means Clustering
- Features: `r_score`, `f_score`, `m_score` (standardized via `StandardScaler`).
- `k = 4` is **hardcoded** in `config.config.N_CLUSTERS`. The choice is justified by the four canonical RFM personas (Champions, Loyal, New Customers, Hibernating) and is a single testable invariant. Tests in `tests/test_rfm.py` enforce `count(*) FROM kmeans_clusters = 4`.
- `random_state=42`, `n_init=10`.
- **Silhouette score** is computed on a 10K sample (full-corpus would be O(n²) memory).
- Cluster labels are assigned **programmatically** by sorting clusters by mean composite score and applying the canonical persona labels.

## 4. Churn Label Construction
- Window: `CHURN_WINDOW_DAYS = 90`.
- A customer is **retained** if they made > 1 order *and* the gap between their first and last order is ≤ 90 days.
- A customer with only 1 order (or whose orders span > 90 days?) is **churned**, note: the latter is rare; in practice most are single-order customers.
- Customers whose first order is < 90 days before the reference date are **excluded** (insufficient observation window).

## 5. XGBoost
- `n_estimators=200`, `max_depth=5`, `learning_rate=0.05`, `subsample=0.8`, `colsample_bytree=0.8`, `eval_metric='logloss'`, `random_state=42`.
- 70/15/15 stratified split. Validation set used as the early-stopping eval set; final metrics reported on the test set.

### Feature set, deviation from the spec
The original feature list included `f_score`, `lifespan_days`, and `avg_order_value`. Those three are direct components of the label, where `retained := (order_count > 1) AND (lifespan_days <= 90)`. Including them as features leaks the label and produces AUC = 1.0, a meaningless result that would not survive analytical scrutiny. The implemented feature set drops those three and keeps:

| Feature | Source |
|---|---|
| `r_score` | RFM recency quintile |
| `m_score` | RFM monetary quintile |
| `recency_days` | Days since last order |
| `monetary` | Total spend |
| `avg_delivery_days` | Mean delivery time |
| `avg_review_score` | Mean review score |
| `top_category_enc` | Top product category (label encoded, top 10 + 'other') |
| `primary_payment_type_enc` | Most common payment type (label encoded) |
| `days_since_first` | Tenure from first order to ref date |

This change is the only methodological deviation from the master prompt and is documented in the source (`src/churn_model.py`) at the feature-list comment.

## 6. SHAP
- `TreeExplainer` with the trained XGBoost model and a 2K random background from the training set (memory cap).
- Mean absolute SHAP value across a 2K test-set sample is used to rank features. All 9 features (post-leakage-pruning) are persisted to `feature_importance`; tests assert the top-5 specifically.
- `summary_plot` saved as `reports/eda_charts/shap_summary.png`.

## 7. DistilBERT Sentiment
- Model: `distilbert-base-uncased-finetuned-sst-2-english` ([model card](https://huggingface.co/distilbert-base-uncased-finetuned-sst-2-english)).
- Truncation at 512 tokens; batch size 32; CPU inference.
- **Caveat:** Olist reviews are primarily Portuguese, while the SST-2 model is English-only. The output should be read as a **noisy proxy** that still correlates strongly with `review_score` and delivery delay. A production system would swap in a multilingual model such as `nlptown/bert-base-multilingual-uncased-sentiment`. This is called out for honesty.

## 8. Pearson Correlation
- Sentiment-vs-delivery: `delivery_days` × binary NEG flag (`1 if NEGATIVE else 0`).
- Computed via `scipy.stats.pearsonr`; sample size = customers with non-null `delivery_days`, typically tens of thousands. With this n, p-values are essentially zero, the inferential interest is in the magnitude of `r`, not the significance test.

## 9. Anthropic LLM Insights
- Model: `claude-haiku-4-5-20251001` (constant `ANTHROPIC_MODEL`).
- `max_tokens=500`. One call per cluster (4 total). System prompt enforces 3–4 sentences + one "Recommended action:" line. Output is persisted to `segment_insights` and to `reports/segment_insights.md`.
- Cost is bounded: 4 short prompts per run; no retry logic since this is a one-shot generation step.
