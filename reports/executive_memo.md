# Executive Memo: Customer Retention Investment Priorities

**To:** Head of Marketing
**From:** Customer Analytics
**Re:** Where to concentrate retention spend in the next fiscal year
**Date:** 2026-05-21
**Length:** 1 page. Data sources and method notes in the appendix.

---

## Recommendation in one line

Reallocate retention budget away from equal-weighted segment campaigns and toward the **Champions and Loyal tiers**, which together generate 78.3% of revenue from 47.8% of the customer base.

## The decision in three numbers

| Finding | Number | Source |
|---|---|---|
| Repeat purchase rate across all customers | **3.06%** | 95,559 customers, full dataset |
| Revenue concentration in top-2 segments | **78.3% of BRL 15.9M total** | RFM tier roll-up, Champions + Loyal |
| Statistical confidence that Champions and Hibernating are distinct revenue tiers | **Welch t-test t = 60.7, p < 0.001** | n = 21,084 Champions vs 22,537 Hibernating, CLV comparison |

The repeat purchase rate of 3.06% means the business is, today, essentially a single-purchase business with a small layer of returning customers. Those returning customers are not evenly distributed: **two segments hold the entire repeat-purchase economy**. Treating all four segments with equivalent marketing spend is, in practical terms, subsidizing customers who will not return regardless of the touch.

## The four tiers, explicit

| Segment | Customers | Avg recency (days) | Avg revenue per customer (BRL) | Estimated CLV (BRL) | Share of revenue |
|---|---|---|---|---|---|
| **Champions** | 21,084 | 226 | 259.57 | 34.17 | 34.5% |
| **Loyal** | 24,629 | 232 | 282.37 | n/a | 43.8% |
| **New Customers** | 27,309 | 129 | 65.23 | n/a | ~14% |
| **Hibernating** | 22,537 | 408 | 73.53 | 7.37 | ~8% |

Champions and Loyal customers spend roughly **4x more per head** than New Customers and Hibernating customers, despite being only ~48% of the base.

## Two secondary findings worth acting on

### 1. Delivery speed is a measurable lever on satisfaction
Customers receiving orders in 0-3 days post positive reviews **31.6%** of the time. Customers waiting 31+ days post positive reviews only **9.3%** of the time. The Pearson correlation between delivery time and negative sentiment is statistically reliable across 38,807 reviews (r = +0.113, p < 1e-100). Improving the long tail of slow shipments has a direct line to review sentiment, which downstream affects future-customer conversion.

### 2. Three categories concentrate negative reviews
Among product categories with 100+ reviews each:
- **audio**: 14.5% positive (vs 25% baseline)
- **market_place**: 15.0% positive
- **office furniture (moveis_escritorio)**: 16.5% positive

A supplier review or QA process spot-check on these three categories is worth a conversation with the category-management team.

## What I recommend, concretely

1. **Reallocate ~70% of retention spend to Champions and Loyal tiers** for the next two quarters. Measure repeat-purchase lift versus the current equal-weight baseline.
2. **Investigate the 31+ day delivery tail.** Currently 2,676 reviews fall in this band. Halving that count should measurably improve the sentiment mix.
3. **Audit the three under-performing categories** (audio, market_place, office furniture). Either supplier issue or product-fit issue, either way actionable.
4. **Re-run this analysis quarterly** to track whether the revenue concentration is widening or narrowing. The pipeline supports a quarterly re-ingest with one batch script.

---

## Appendix

**Pipeline.** PostgreSQL ETL on 99,441 orders, 10 documented cleaning rules, K-means segmentation on standardized RFM scores (k=4, silhouette 0.275). Source code and methodology: `docs/methodology.md`. Lineage: `docs/data_lineage.md`. Data dictionary: `docs/data_dictionary.md`.

**Statistical method (Welch t-test).** Two-sample Welch test for unequal variances comparing CLV distributions. Champions n = 21,084, mean BRL 34.17. Hibernating n = 22,537, mean BRL 7.37. Welch t = 60.7, two-sided p essentially zero (below double-precision floor). Effect size large enough to be visible without inferential testing, the test is included for documentation rigor.

**Statistical method (Pearson r).** Linear correlation between `delivery_days` and a binary negative-sentiment flag (1 if DistilBERT label = NEGATIVE, else 0) across reviews with non-null delivery times. n = 38,807. r = +0.113. p ≈ 5.8 × 10^-110. Sentiment scoring uses an English SST-2 model on Portuguese text and produces a noisy proxy. The sign and statistical significance are reliable. The absolute magnitude is conservative.

**Reproducibility.** `pytest tests/ -v` runs 20 assertions over the populated database and on-disk artifacts. All pass at time of writing.

**Caveats.** Olist data covers 2016-2018, mostly Brazilian customers, retail product mix. Generalization to other markets or B2B segments would require re-fitting.
