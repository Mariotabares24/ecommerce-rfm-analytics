import os
from dotenv import load_dotenv

load_dotenv()

# ── Database ──────────────────────────────────────────────────────────────────
DB_HOST     = os.getenv("POSTGRES_HOST", "localhost")
DB_PORT     = os.getenv("POSTGRES_PORT", "5432")
DB_NAME     = os.getenv("POSTGRES_DB", "ecommerce_rfm_db")
DB_USER     = os.getenv("POSTGRES_USER", "postgres")
DB_PASSWORD = os.getenv("POSTGRES_PASSWORD", "")
DATABASE_URL = f"postgresql://{DB_USER}:{DB_PASSWORD}@{DB_HOST}:{DB_PORT}/{DB_NAME}"

# ── Anthropic — NEVER change this model string ────────────────────────────────
ANTHROPIC_MODEL   = "claude-haiku-4-5-20251001"
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")

# ── File paths ────────────────────────────────────────────────────────────────
RAW_DATA_DIR       = "data/raw"
PROCESSED_DATA_DIR = "data/processed"
EXPORTS_DIR        = "data/exports"
EDA_CHARTS_DIR     = "reports/eda_charts"
EXCEL_REPORT_PATH  = "reports/ecommerce_report.xlsx"
INSIGHTS_MD_PATH   = "reports/segment_insights.md"

# ── RFM constants ─────────────────────────────────────────────────────────────
RFM_QUINTILES     = 5     # 1–5 scoring scale
N_CLUSTERS        = 4     # K-means segments — keep at 4, tests depend on this
CHURN_WINDOW_DAYS = 90    # repeat purchase window for churn label construction
