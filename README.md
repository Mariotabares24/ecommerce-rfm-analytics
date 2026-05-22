# E-commerce Customer Analytics: RFM Segmentation, Cohort Retention, and BI Reporting

![Python](https://img.shields.io/badge/Python-3.12-blue)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-18-blue)
![Power_BI](https://img.shields.io/badge/Power_BI-Desktop-yellow)
![Streamlit](https://img.shields.io/badge/Streamlit-1.30+-red)
![Excel](https://img.shields.io/badge/Excel-openpyxl-green)
![License](https://img.shields.io/badge/License-MIT-green)

## Business problem

A Brazilian e-commerce marketplace is growing revenue but suffers a **3.06% repeat purchase rate**. The marketing team needs to know:

1. Which customers actually drive revenue and which look identical on paper but don't.
2. Whether delivery performance correlates with customer satisfaction.
3. Where to concentrate retention spend instead of distributing it equally.

This pipeline answers all three with statistically defensible numbers shipped through three BI surfaces (Streamlit, Excel, Power BI).

## Headline findings

- **Two of four customer tiers drive 78.3% of revenue from 47.8% of customers** (Champions and Loyal segments). The remaining two tiers split 21.7% of revenue across 52.2% of customers. Marketing budget should follow the revenue, not the headcount.
- **CLV gap between Champions and Hibernating customers is structural, not noise.** Champions average BRL 34.17 in estimated CLV, Hibernating average BRL 7.37. Welch t-test confirms the gap (t = 60.7, p < 0.001, n = 43,621). Defensible basis for differentiated retention investment.
- **Delivery speed directly impacts review sentiment.** Customers receiving orders in 0-3 days post positive reviews 31.6% of the time. Customers waiting 31+ days post positive reviews only 9.3% of the time. Pearson r = +0.113 (p < 1e-100, n = 38,807) across 40K Portuguese-language reviews.
- **Three product categories are concentrating negative reviews:** audio (14.5% positive), market_place (15.0% positive), office furniture (16.5% positive) versus a 25% positive baseline across the catalog. Worth a supplier or QA conversation.

## Headline numbers

| Metric | Value |
|---|---|
| Orders ingested | 99,441 |
| Distinct customers analyzed | 95,559 |
| Customer segments (K-means k=4) | Champions, Loyal, New Customers, Hibernating |
| Revenue concentration | 78.3% from top-2 tiers (47.8% of customers) |
| Repeat purchase rate | 3.06% |
| Average delivery time | 12.1 days |
| Reviews scored | 39,860 |
| Cleaning rules applied | 10, all logged |
| Tests passing | 20 / 20 |

## Deliverables (three BI surfaces from one PostgreSQL source)

| Surface | Audience | Path |
|---|---|---|
| **Streamlit dashboard** (3 pages) | Data team, interactive exploration | `streamlit run src/dashboard.py` |
| **Excel report** (4 sheets, conditional formatting) | Executives, offline review | `reports/ecommerce_report.xlsx` |
| **Power BI rebuild guide** | BI team, enterprise reporting | `docs/powerbi_dashboard_guide.md` |
| **Executive memo** (1 page) | Head of Marketing, decision-ready | `reports/executive_memo.md` |
| **Segment recommendations** (1 per cluster) | Marketing team | `reports/segment_insights.md` |

## Tech stack

| Layer | Tool |
|---|---|
| Database | PostgreSQL 18 |
| ETL | Python (pandas, SQLAlchemy) |
| Statistical analysis | scipy (Pearson r, Welch t-test) |
| Segmentation | scikit-learn (K-means k=4) |
| Dashboards | Streamlit, Power BI Desktop |
| Reporting | openpyxl (Excel), Markdown |
| Testing | pytest (20 assertions) |

## Architecture

```
Olist CSVs (8 files) → PostgreSQL ETL (8 source tables + 9 derived)
   → 10 cleaning rules + quarantine log
     → RFM quintile scoring → K-means k=4 segmentation
       → CLV estimate per customer
         → Cohort retention matrix (monthly)
           → Sector / revenue decomposition
             → Statistical correlation (delivery vs sentiment)
               → BI delivery surfaces (Streamlit, Excel, Power BI)
```

Full DAG: [`docs/data_lineage.md`](docs/data_lineage.md). Methodology: [`docs/methodology.md`](docs/methodology.md). Data dictionary: [`docs/data_dictionary.md`](docs/data_dictionary.md).

## Setup

### Prerequisites
Python 3.9+, PostgreSQL 15+, ~2 GB disk.

### Install
```powershell
git clone <repo>
cd ecommerce-rfm-analytics
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```
Fill `.env` with your real PostgreSQL credentials.

### Database
```powershell
$env:PGPASSWORD = "yourpassword"
psql -U postgres -c "CREATE DATABASE ecommerce_rfm_db;"
psql -U postgres -d ecommerce_rfm_db -f sql/01_create_schema.sql
```

### Place the data
Download the [Olist dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) and drop all 8 CSVs into `data/raw/`.

### Run the full pipeline
```cmd
run_pipeline.bat
```
or step by step:
```cmd
python src/ingest.py
python src/clean.py
python src/rfm_engine.py
python src/churn_model.py
python src/sentiment_nlp.py
python src/llm_insights.py
python src/eda.py
python src/excel_report.py
streamlit run src/dashboard.py
```

## CLV methodology (Finance minor bridge)

The CLV formula `(monetary / frequency) × frequency × lifespan_years` is a deliberate **discounted cash flow analog** from corporate finance. Each customer is a revenue stream whose present value is approximated by order size, purchase cadence, and relationship duration. This connects directly to corporate-valuation coursework in my Finance minor. Full derivation in [`docs/methodology.md`](docs/methodology.md).

## Data quality

Ten cleaning rules applied in order. Each rule writes one row to `data_quality_log` (record count, action, rationale). Rules that drop records (null PK, canceled orders, non-positive payments, out-of-range scores) write the originals into `quarantine` as JSONB so nothing is irrecoverably lost.

## Testing

```cmd
pytest tests/ -v
```
20 tests across 5 files. Critical assertions enforce headline claims: exactly 4 K-means clusters, exactly 4 segment recommendations, exactly 10 cleaning-rule log entries, all chart PNGs generated.

## Advanced techniques (also included)

Beyond the core DA stack above, this project layers in three modern techniques. These are useful but optional context for a DA reading: the core analytics conclusions hold without them.

- **XGBoost churn classifier with SHAP interpretability.** Predicts 90-day repeat-purchase likelihood across 78K customers. Test AUC-ROC = 0.901. SHAP TreeExplainer ranks the top 5 churn drivers. See `reports/eda_charts/roc_curve.png` and `reports/eda_charts/shap_summary.png`. *Note: the original feature list had label leakage that produced AUC = 1.0. The fix is documented in `docs/methodology.md`.*
- **DistilBERT NLP sentiment scoring on review text.** 39,860 free-text reviews tagged POSITIVE/NEGATIVE. Output feeds the Pearson correlation in the headline findings. Caveat: SST-2 is English-trained but reviews are Portuguese, so labels are a noisy proxy. A multilingual model would tighten this.
- **Anthropic Claude API marketing-action generator.** One targeted recommendation per cluster (`reports/segment_insights.md`). Model constant: `claude-haiku-4-5-20251001`.

## Screenshots

### Page 1. KPI Overview
Total revenue, total orders, repeat purchase rate, average delivery time, sentiment mix, revenue by state, monthly order volume, and top product categories. Filterable by date, category, and customer state.

![KPI Overview](screenshots/dashboard_kpi.png)

### Page 2. Customer Segments
The 4 K-means segments (Champions, Loyal, New Customers, Hibernating) profiled side by side, with the cluster scatter, churn-rate-by-segment bar, the SHAP feature-importance plot, the AI-generated marketing recommendations (one per segment), and the top 25 customers by CLV with churn-risk badges.

![Customer Segments](screenshots/dashboard_segments.png)

### Page 3. Cohort Retention
Monthly cohort retention heatmap (cohort_month x months_since_first), CLV distribution by segment, and revenue decomposition by category and state.

![Cohort Retention](screenshots/dashboard_cohort.png)

### Bonus: Power BI Dashboard
A second BI surface built from the same Postgres source by following the step-by-step rebuild instructions in `docs/powerbi_dashboard_guide.md`. Demonstrates that the same insights ship cleanly through Microsoft's BI stack.

![Power BI Dashboard](screenshots/powerbi_dashboard.png)

File paths used above (all present in the `screenshots/` folder of this repo):
- `screenshots/dashboard_kpi.png`
- `screenshots/dashboard_segments.png`
- `screenshots/dashboard_cohort.png`
- `screenshots/powerbi_dashboard.png`

## License
MIT.
