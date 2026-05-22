import pandas as pd


def test_rfm_scores_populated(engine):
    n = pd.read_sql("SELECT COUNT(*) AS n FROM rfm_scores",
                    engine).iloc[0]["n"]
    assert n > 80_000, f"Expected 80K+ rfm_scores rows, got {n}"


def test_rfm_scores_in_range(engine):
    bad = pd.read_sql("""
        SELECT COUNT(*) AS n FROM rfm_scores
        WHERE r_score NOT BETWEEN 1 AND 5
           OR f_score NOT BETWEEN 1 AND 5
           OR m_score NOT BETWEEN 1 AND 5
    """, engine).iloc[0]["n"]
    assert bad == 0, f"Found {bad} rows with out-of-range RFM scores"


def test_exactly_four_clusters(engine):
    """Spec requires exactly 4 K-means clusters."""
    n = pd.read_sql("SELECT COUNT(*) AS n FROM kmeans_clusters",
                    engine).iloc[0]["n"]
    assert n == 4, f"Expected exactly 4 K-means clusters, got {n}"


def test_cluster_ids_zero_through_three(engine):
    ids = pd.read_sql(
        "SELECT DISTINCT cluster_id FROM kmeans_clusters ORDER BY cluster_id",
        engine)["cluster_id"].tolist()
    assert ids == [0, 1, 2, 3], f"Expected cluster IDs 0-3, got {ids}"
