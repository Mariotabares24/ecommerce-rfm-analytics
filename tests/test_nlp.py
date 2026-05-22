import os
import pandas as pd


def test_review_sentiment_populated(engine):
    n = pd.read_sql("SELECT COUNT(*) AS n FROM review_sentiment",
                    engine).iloc[0]["n"]
    assert n > 0, "review_sentiment empty — did sentiment_nlp.py run?"


def test_sentiment_labels_valid(engine):
    bad = pd.read_sql("""
        SELECT COUNT(*) AS n FROM review_sentiment
        WHERE sentiment_label NOT IN ('POSITIVE', 'NEGATIVE')
    """, engine).iloc[0]["n"]
    assert bad == 0, f"Found {bad} invalid sentiment labels"


def test_segment_insights_has_four_rows(engine):
    """Spec requires exactly 4 segment insights (one per K-means cluster)."""
    n = pd.read_sql("SELECT COUNT(*) AS n FROM segment_insights",
                    engine).iloc[0]["n"]
    assert n == 4, f"Expected 4 segment_insights rows, got {n}"


def test_insights_markdown_exists():
    assert os.path.exists("reports/segment_insights.md"), \
        "segment_insights.md not found"


def test_powerbi_guide_exists():
    assert os.path.exists("docs/powerbi_dashboard_guide.md"), \
        "Power BI guide not found"
