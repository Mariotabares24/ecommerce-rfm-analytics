import pandas as pd


def test_data_quality_log_has_ten_entries(engine):
    n = pd.read_sql("SELECT COUNT(*) AS n FROM data_quality_log",
                    engine).iloc[0]["n"]
    assert n == 10, f"Expected exactly 10 DQ log entries, got {n}"


def test_quarantine_has_records(engine):
    n = pd.read_sql("SELECT COUNT(*) AS n FROM quarantine",
                    engine).iloc[0]["n"]
    assert n > 0, "quarantine is empty — cleaning rules likely didn't run"


def test_no_impossible_delivery_days(engine):
    n = pd.read_sql(
        "SELECT COUNT(*) AS n FROM orders WHERE delivery_days < 0",
        engine).iloc[0]["n"]
    assert n == 0, f"Found {n} orders with delivery_days < 0 after cleaning"
