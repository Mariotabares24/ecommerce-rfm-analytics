"""
Phase 7: LLM-powered segment insights via the Anthropic API.

Model: ANTHROPIC_MODEL (claude-haiku-4-5-20251001) — referenced from
config.config so the model string never lives anywhere else.

Run:  python src/llm_insights.py
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import anthropic
import pandas as pd
from sqlalchemy import create_engine, text

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config.config import (ANTHROPIC_API_KEY, ANTHROPIC_MODEL,  # noqa: E402
                           DATABASE_URL, INSIGHTS_MD_PATH)

MD_PATH = ROOT / INSIGHTS_MD_PATH


def _generate(client: anthropic.Anthropic, row: dict) -> str:
    context = {
        "segment_id":          int(row["cluster_id"]),
        "segment_label":       row["cluster_label"],
        "size":                int(row["size"]),
        "avg_recency_days":    round(float(row["avg_recency"]), 1),
        "avg_frequency":       round(float(row["avg_frequency"]), 2),
        "avg_monetary_brl":    round(float(row["avg_monetary"]), 2),
        "churn_rate":          f"{float(row['churn_rate']):.2%}",
        "top_categories":      row["top_categories"],
        "avg_delivery_days":   round(float(row["avg_delivery_days"]), 1),
        "avg_sentiment_score": round(float(row["avg_sentiment_score"]), 4),
    }

    system_prompt = (
        "You are a senior e-commerce analyst at a Brazilian retail company. "
        "You write concise, actionable business insights for the marketing team. "
        "Your tone is professional but direct. "
        "Never use bullet points. Write exactly 3-4 sentences of insight followed by "
        "exactly 1 recommended marketing action starting with 'Recommended action:'"
    )
    user_prompt = (
        f"Here is the profile for Customer Segment {context['segment_id']} "
        f"({context['segment_label']}):\n\n"
        f"{json.dumps(context, indent=2)}\n\n"
        "Generate business insight and one recommended marketing action for this segment."
    )

    resp = client.messages.create(
        model=ANTHROPIC_MODEL,
        max_tokens=500,
        system=system_prompt,
        messages=[{"role": "user", "content": user_prompt}],
    )
    return resp.content[0].text.strip()


def _write_markdown(clusters: pd.DataFrame, insights: list[dict]) -> None:
    insight_by_id = {i["segment_id"]: i["insight_text"] for i in insights}
    lines = [
        "# E-commerce Customer Segment Insights",
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Model: {ANTHROPIC_MODEL}",
        "",
        "---",
        "",
    ]
    for _, r in clusters.iterrows():
        cid = int(r["cluster_id"])
        lines += [
            f"## Segment {cid}: {r['cluster_label']} ({int(r['size']):,} customers)",
            f"**Profile:** Recency {float(r['avg_recency']):.1f} days | "
            f"Frequency {float(r['avg_frequency']):.2f} orders | "
            f"Monetary BRL {float(r['avg_monetary']):,.2f}",
            f"**Churn Rate:** {float(r['churn_rate']):.2%}",
            "",
            insight_by_id.get(cid, "_(missing)_"),
            "",
            "---",
            "",
        ]
    MD_PATH.parent.mkdir(parents=True, exist_ok=True)
    MD_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"[llm] wrote {MD_PATH}")


def main() -> None:
    if not ANTHROPIC_API_KEY:
        raise SystemExit("ANTHROPIC_API_KEY not set in .env")

    engine = create_engine(DATABASE_URL)
    clusters = pd.read_sql("SELECT * FROM kmeans_clusters ORDER BY cluster_id", engine)
    print(f"[llm] {len(clusters)} segments to summarize via {ANTHROPIC_MODEL}")

    client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
    insights = []
    for _, row in clusters.iterrows():
        txt = _generate(client, row.to_dict())
        insights.append({
            "segment_id":   int(row["cluster_id"]),
            "insight_text": txt,
            "generated_at": datetime.now(),
        })
        print(f"[llm] segment {int(row['cluster_id'])} ({row['cluster_label']}): "
              f"{len(txt)} chars")

    with engine.begin() as conn:
        conn.execute(text("TRUNCATE TABLE segment_insights RESTART IDENTITY"))
    pd.DataFrame(insights).to_sql("segment_insights", engine,
                                  if_exists="append", index=False)
    print(f"[llm] segment_insights: {len(insights)} rows")

    _write_markdown(clusters, insights)
    print("\n[llm] done.")


if __name__ == "__main__":
    main()
