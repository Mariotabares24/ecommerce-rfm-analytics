import os
import pandas as pd


def test_churn_predictions_populated(engine):
    n = pd.read_sql("SELECT COUNT(*) AS n FROM churn_predictions",
                    engine).iloc[0]["n"]
    assert n > 0, "churn_predictions is empty"


def test_churn_probabilities_valid(engine):
    bad = pd.read_sql("""
        SELECT COUNT(*) AS n FROM churn_predictions
        WHERE churn_probability < 0 OR churn_probability > 1
    """, engine).iloc[0]["n"]
    assert bad == 0, f"Found {bad} probabilities outside [0,1]"


def test_feature_importance_top5_exists(engine):
    n = pd.read_sql(
        "SELECT COUNT(*) AS n FROM feature_importance WHERE rank <= 5",
        engine).iloc[0]["n"]
    assert n == 5, f"Expected 5 top features stored, got {n}"


def test_roc_curve_chart_exists():
    assert os.path.exists("reports/eda_charts/roc_curve.png"), \
        "ROC curve PNG not found"


def test_shap_summary_chart_exists():
    assert os.path.exists("reports/eda_charts/shap_summary.png"), \
        "SHAP summary PNG not found"
