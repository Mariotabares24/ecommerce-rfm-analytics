# Power BI Dashboard, Beginner Walkthrough

Reproduce the three Streamlit pages in Power BI Desktop using the CSVs the pipeline exports to `data/exports/`.

## 1. Prerequisites
1. Install **Power BI Desktop (free)** for Windows: https://powerbi.microsoft.com/en-us/desktop/
2. Confirm these CSVs exist in `data/exports/`:
   - `customers_rfm.csv`
   - `cluster_profiles.csv`
   - `cohort_retention.csv`
   - `sentiment_summary.csv`
   - `revenue_by_category.csv`
   - `revenue_by_state.csv`
   - `revenue_by_seller_top20.csv`
   - `churn_predictions.csv`

If any are missing, rerun `python src/rfm_engine.py`, `python src/churn_model.py`, and `python src/sentiment_nlp.py`.

## 2. Loading the Data
1. Open Power BI Desktop.
2. **Home** → **Get Data** → **Text/CSV** → pick `customers_rfm.csv` → **Load**.
3. Repeat for each CSV in step 1.
4. After each load, the table appears in the **Fields** pane on the right.

**Data types to verify** (Power Query → column header → right-click → **Change Type**):
- `customers_rfm.csv`: `customer_unique_id` = Text; `recency_days`, `frequency`, `r_score`, `f_score`, `m_score`, `cluster_id` = Whole Number; `monetary`, `rfm_composite`, `clv_estimate` = Decimal Number; `cluster_label` = Text.
- `churn_predictions.csv`: `churn_probability` = Decimal; `predicted_churn` = True/False.
- `cohort_retention.csv`: first column (cohort month) = Text; all month columns = Decimal Number.
- `sentiment_summary.csv`: counts = Whole; `positive_pct`, `avg_sentiment_score`, `avg_delivery_days` = Decimal.

## 3. Building Table Relationships
1. Click the **Model** view (the third icon in the left rail, looks like nested tables).
2. Drag `customers_rfm[customer_unique_id]` onto `churn_predictions[customer_unique_id]` to create a relationship.
3. In the dialog, set **Cardinality** = *One to one (1:1)* and **Cross filter direction** = *Both*. Click **OK**.
4. Drag `customers_rfm[cluster_id]` onto `cluster_profiles[cluster_id]`. Cardinality = *Many to one (\*:1)*.
5. `sentiment_summary`, `revenue_by_*`, and `cohort_retention` remain standalone (no relationships needed).

## 4. Page 1, KPI Overview
Add a new page tab at the bottom and rename it **"KPI Overview"**.

**KPI Cards (insert four):**
1. **Insert → Card**. Drag `customers_rfm[monetary]` into Values. In the value's drop-down, choose **Sum**. Click **Format** → **Visual** → **General** → rename to "Total Revenue". Apply BRL format.
2. **Insert → Card**. Drag `customers_rfm[customer_unique_id]` into Values → choose **Count (Distinct)**. Title "Total Customers".
3. **Insert → Card**. Drag `customers_rfm[frequency]` into Values → choose **Sum**. Title "Total Orders".
4. **Insert → Card**. Drag `customers_rfm[clv_estimate]` into Values → choose **Average**. Title "Avg CLV".

**Order volume over time**, Power BI doesn't have a timestamp column in these exports; if you want a time series, load `data/exports/cohort_retention.csv` and plot the cohort sizes (column index 0) as a line.

**Revenue by category**, **Insert → Bar chart (horizontal)**. Drag `revenue_by_category[category]` to Y-axis, `revenue_by_category[revenue]` to X-axis. Sort by revenue descending.

**Revenue by state**, **Insert → Map** (or Bar). Drag `revenue_by_state[state]` to Location, `revenue_by_state[revenue]` to Size.

## 5. Page 2, Customer Segments
Add page **"Customer Segments"**.

**Scatter chart:**
- **Insert → Scatter chart**.
- X-axis: `cluster_profiles[avg_monetary]`
- Y-axis: `cluster_profiles[avg_frequency]`
- Size: `cluster_profiles[size]`
- Legend: `cluster_profiles[cluster_label]`

**Clustered bar, Churn rate per cluster:**
- **Insert → Clustered bar chart**.
- Y-axis: `cluster_profiles[cluster_label]`; X-axis: `cluster_profiles[churn_rate]`.
- Apply conditional color on X bars: **Format → Visual → Bars → fx → Format style: Gradient**; min green (0), middle yellow (0.5), max red (1).

**Top 25 at-risk table:**
- **Insert → Table**. Drag `churn_predictions[customer_unique_id, churn_probability, predicted_churn]`.
- **Visual filter**: `churn_probability` Top N → Top 25 by `churn_probability`.

## 6. Page 3, Cohort Retention
Add page **"Cohort Retention"**.

**Matrix heatmap:**
- **Insert → Matrix**.
- Rows: `cohort_retention[Column1]` (or whatever the cohort-month column is called after import).
- Columns: this CSV is already in wide format, so each month column (0, 1, 2…) is its own field, drag the first 12 into **Values** in order.
- **Format → Cell elements → Background color → On**, choose color scale (green → yellow → red, min 0, max 1).

**CLV box-plot equivalent:**
- Power BI doesn't ship a native box plot. The simplest stand-in is a **clustered column** of average CLV per `cluster_label` (drag `customers_rfm[clv_estimate]` Average to Y, `cluster_label` to X). For a true box plot, install the **Box and Whisker Chart** custom visual from the marketplace.

## 7. DAX Measures
Open the **Modeling** ribbon → **New Measure**. Paste each:

```dax
Repeat Purchase Rate =
DIVIDE(
    CALCULATE(DISTINCTCOUNT(customers_rfm[customer_unique_id]),
              customers_rfm[frequency] > 1),
    DISTINCTCOUNT(customers_rfm[customer_unique_id])
)

Total Revenue =
SUM(customers_rfm[monetary])

Avg Churn Probability =
AVERAGE(churn_predictions[churn_probability])

% Positive Sentiment =
DIVIDE(
    SUMX(sentiment_summary, sentiment_summary[positive_count]),
    SUMX(sentiment_summary, sentiment_summary[positive_count]) +
    SUMX(sentiment_summary, sentiment_summary[negative_count])
)
```

After creating each measure, drag it onto a Card visual to confirm the value.

## 8. Conditional Formatting
- **Churn Rate bar chart**, Format → Bars → fx → Gradient → green (0%) → red (100%).
- **Cohort heatmap**, Format → Cell elements → Background color → Color scale.
- **Sentiment summary table**, select Positive % column → Format → Cell elements → Background color → green > 70%, yellow 50–70%, red < 50%.

## 9. Publishing to the Power BI Service
1. **File → Save as** → save the `.pbix` somewhere outside `data/exports/` (which is gitignored).
2. Sign in: **Home → Sign In** with your free Power BI account (Microsoft 365 work/school account, or create one at app.powerbi.com).
3. **Home → Publish → My Workspace**.
4. Open https://app.powerbi.com to view the report online and share a read-only link.

## 10. Troubleshooting
- **"Can't load CSV, too large"**: open the CSV in Excel first to confirm it isn't empty, then retry. For very large files use **Get Data → Text/CSV** with **Encoding: UTF-8**.
- **Relationship dialog says "ambiguous"**: you probably have multiple paths between tables. Right-click each unwanted relationship in Model view → Delete.
- **DAX measure shows BLANK**: usually the column name has changed after re-export. Re-pick the column in the measure editor.
