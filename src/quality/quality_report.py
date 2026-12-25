"""Data Quality summary report generator (Mission 2 & Report #11)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from src.quality.validators import summarize_issues_by_reason
from src.utils.logger import get_logger

logger = get_logger("quickcart.quality_report")


def build_quality_summary(
    spark: SparkSession,
    raw_dfs: Dict[str, DataFrame],
    clean_dfs: Dict[str, DataFrame],
    rejected_dfs: Dict[str, DataFrame],
    output_dir: str | Path | None = None,
) -> Dict[str, Any]:
    """Build per-table DQ metrics and exploded rejection reason breakdown."""
    table_stats = []
    issue_frames = []

    for name in ["orders", "customers", "products", "payments", "deliveries"]:
        raw_cnt = raw_dfs[name].count()
        clean_cnt = clean_dfs[name].count()
        rej_cnt = rejected_dfs[name].count()
        soft_warn_cnt = clean_dfs[name].filter(F.col("quality_issue") != "NONE").count()
        rej_rate = round((rej_cnt / raw_cnt) * 100.0, 3) if raw_cnt > 0 else 0.0

        table_stats.append({
            "dataset": name,
            "raw_count": raw_cnt,
            "clean_count": clean_cnt,
            "rejected_count": rej_cnt,
            "soft_warning_count": soft_warn_cnt,
            "rejection_rate_pct": rej_rate,
            "balance_ok": (clean_cnt + rej_cnt == raw_cnt),
        })
        issue_df = summarize_issues_by_reason(rejected_dfs[name], name)
        issue_frames.append(issue_df)
        logger.info(
            "DQ [%s] raw=%d | clean=%d | rejected=%d (%.2f%%) | soft_warnings=%d | balanced=%s",
            name, raw_cnt, clean_cnt, rej_cnt, rej_rate, soft_warn_cnt, clean_cnt + rej_cnt == raw_cnt,
        )

    combined_issues = issue_frames[0]
    for f in issue_frames[1:]:
        combined_issues = combined_issues.unionByName(f)

    issue_rows = [r.asDict() for r in combined_issues.orderBy("dataset", F.desc("record_count")).collect()]
    report = {
        "table_summary": table_stats,
        "issue_breakdown": issue_rows,
    }

    if output_dir:
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        with (out / "data_quality_report.json").open("w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2)

        # Save flat CSV summary for business stakeholders
        summary_df = spark.createDataFrame(table_stats)
        summary_df.coalesce(1).write.mode("overwrite").option("header", "true").csv(str(out / "data_quality_summary_csv"))
        combined_issues.orderBy("dataset", F.desc("record_count")).coalesce(1).write.mode("overwrite").option(
            "header", "true"
        ).csv(str(out / "data_quality_issues_csv"))

    return report
