"""Stage 11: End-to-end Data Reconciliation Report (Mission 8 & Report #12)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from src.utils.logger import get_logger

logger = get_logger("quickcart.reconciliation")


def build_reconciliation_report(
    spark: SparkSession,
    raw_dfs: Dict[str, DataFrame],
    clean_dfs: Dict[str, DataFrame],
    rejected_dfs: Dict[str, DataFrame],
    join_metrics: Dict[str, Any],
    enriched_orders_df: DataFrame,
    curated_orders_parquet_path: str | Path,
    output_dir: str | Path,
) -> Dict[str, Any]:
    """Reconcile record counts and financial totals across every pipeline stage."""
    stage_rows = []
    for name in ["orders", "customers", "products", "payments", "deliveries"]:
        src_cnt = raw_dfs[name].count()
        acc_cnt = clean_dfs[name].count()
        rej_cnt = rejected_dfs[name].count()
        variance = src_cnt - (acc_cnt + rej_cnt)
        stage_rows.append({
            "dataset": name,
            "source_records": src_cnt,
            "accepted_clean_records": acc_cnt,
            "rejected_records": rej_cnt,
            "source_minus_clean_plus_rejected": variance,
            "reconciled": variance == 0,
        })

    # Financial & read-back reconciliation for curated orders
    enriched_agg = enriched_orders_df.agg(
        F.count("order_id").alias("rows"),
        F.round(F.sum("gross_amount"), 2).alias("gross"),
        F.round(F.sum("discount_amount"), 2).alias("discount"),
        F.round(F.sum("net_sales"), 2).alias("net_sales"),
    ).first().asDict()

    parquet_df = spark.read.parquet(str(curated_orders_parquet_path))
    pq_agg = parquet_df.agg(
        F.count("order_id").alias("rows"),
        F.round(F.sum("gross_amount"), 2).alias("gross"),
        F.round(F.sum("discount_amount"), 2).alias("discount"),
        F.round(F.sum("net_sales"), 2).alias("net_sales"),
    ).first().asDict()

    formula_check = abs(
        (float(enriched_agg["gross"]) - float(enriched_agg["discount"])) - float(enriched_agg["net_sales"])
    ) < 5.0

    report = {
        "overall_reconciled": (
            all(r["reconciled"] for r in stage_rows)
            and bool(join_metrics["row_multiplication_prevented"])
            and formula_check
        ),
        "table_reconciliation": stage_rows,
        "join_reconciliation": join_metrics,
        "financial_reconciliation": {
            "in_memory_batch_rows": int(enriched_agg["rows"]),
            "in_memory_gross": float(enriched_agg["gross"]),
            "in_memory_discount": float(enriched_agg["discount"]),
            "in_memory_net_sales": float(enriched_agg["net_sales"]),
            "parquet_total_rows": int(pq_agg["rows"]),
            "parquet_total_gross": float(pq_agg["gross"]),
            "parquet_total_discount": float(pq_agg["discount"]),
            "parquet_total_net_sales": float(pq_agg["net_sales"]),
            "gross_minus_discount_equals_net_sales": formula_check,
        },
    }

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "reconciliation_report.json").open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)

    rec_df = spark.createDataFrame(stage_rows)
    rec_df.coalesce(1).write.mode("overwrite").option("header", "true").csv(str(out / "12_reconciliation_report_csv"))

    logger.info("Reconciliation report saved | overall_reconciled=%s", report["overall_reconciled"])
    return report
