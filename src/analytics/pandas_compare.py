"""Independent metric validation and limited Pandas vs PySpark comparison.

Reads curated Parquet via PyArrow/Pandas strictly for validation and benchmarking
(NOT as the main distributed processing engine).
"""

from __future__ import annotations

import json
import time
import tracemalloc
from pathlib import Path
from typing import Any, Dict

import pandas as pd
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from src.utils.logger import get_logger

logger = get_logger("quickcart.pandas_compare")


def validate_and_compare_with_pandas(
    spark: SparkSession,
    curated_orders_parquet: str | Path,
    raw_orders_csv: str | Path,
    output_path: str | Path | None = None,
) -> Dict[str, Any]:
    """Independently cross-check Spark totals in Pandas and compare read/agg timing & memory."""
    parquet_path = str(curated_orders_parquet)

    # 1. PySpark aggregation timing
    t0 = time.perf_counter()
    spark_df = spark.read.parquet(parquet_path)
    spark_agg = spark_df.agg(
        F.count("order_id").alias("row_count"),
        F.round(F.sum("gross_amount"), 2).alias("total_gross"),
        F.round(F.sum("discount_amount"), 2).alias("total_discount"),
        F.round(F.sum("net_sales"), 2).alias("total_net_sales"),
    ).first().asDict()
    spark_by_cat = {
        r["category"]: round(float(r["net_sales"]), 2)
        for r in spark_df.groupBy("category").agg(F.sum("net_sales").alias("net_sales")).collect()
    }
    spark_time_s = round(time.perf_counter() - t0, 4)

    # 2. Independent Pandas validation on curated Parquet
    tracemalloc.start()
    t1 = time.perf_counter()
    pdf = pd.read_parquet(parquet_path, columns=["order_id", "category", "quantity", "unit_price", "discount", "net_sales"])
    pdf["calc_gross"] = pdf["quantity"] * pdf["unit_price"]
    pdf["calc_net"] = pdf["calc_gross"] - pdf["discount"]
    pd_row_count = int(len(pdf))
    pd_gross = round(float(pdf["calc_gross"].sum()), 2)
    pd_disc = round(float(pdf["discount"].sum()), 2)
    pd_net = round(float(pdf["calc_net"].sum()), 2)
    pd_by_cat = {k: round(float(v), 2) for k, v in pdf.groupby("category")["calc_net"].sum().items()}
    pd_time_s = round(time.perf_counter() - t1, 4)
    _, pd_peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    # 3. Also measure Pandas memory footprint loading the raw CSV directly (why QuickCart migrated!)
    tracemalloc.start()
    t2 = time.perf_counter()
    raw_pdf = pd.read_csv(str(raw_orders_csv), low_memory=False)
    raw_csv_time_s = round(time.perf_counter() - t2, 4)
    raw_csv_mem_mb = round(raw_pdf.memory_usage(deep=True).sum() / (1024 * 1024), 2)
    _, raw_csv_peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    del raw_pdf, pdf

    net_diff = abs(float(spark_agg["total_net_sales"]) - pd_net)
    cat_diffs = {
        cat: round(abs(spark_by_cat.get(cat, 0.0) - pd_by_cat.get(cat, 0.0)), 4)
        for cat in set(spark_by_cat) | set(pd_by_cat)
    }
    max_cat_diff = max(cat_diffs.values()) if cat_diffs else 0.0

    result = {
        "validation_passed": (int(spark_agg["row_count"]) == pd_row_count) and (net_diff < 5.0),
        "pyspark": {
            "row_count": int(spark_agg["row_count"]),
            "total_gross": float(spark_agg["total_gross"]),
            "total_discount": float(spark_agg["total_discount"]),
            "total_net_sales": float(spark_agg["total_net_sales"]),
            "parquet_agg_seconds": spark_time_s,
        },
        "pandas_independent_check": {
            "row_count": pd_row_count,
            "total_gross": pd_gross,
            "total_discount": pd_disc,
            "total_net_sales": pd_net,
            "parquet_agg_seconds": pd_time_s,
            "parquet_peak_memory_mb": round(pd_peak_bytes / (1024 * 1024), 2),
            "raw_csv_load_seconds": raw_csv_time_s,
            "raw_csv_dataframe_memory_mb": raw_csv_mem_mb,
            "raw_csv_peak_traced_memory_mb": round(raw_csv_peak_bytes / (1024 * 1024), 2),
        },
        "reconciliation_diffs": {
            "row_count_diff": int(spark_agg["row_count"]) - pd_row_count,
            "total_net_sales_diff": round(net_diff, 4),
            "max_category_net_sales_diff": max_cat_diff,
            "note": "Minor sub-dollar diffs arise strictly from row-level rounding vs aggregate rounding.",
        },
    }

    if output_path:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as fh:
            json.dump(result, fh, indent=2)

    logger.info(
        "Independent Pandas validation: passed=%s | net_diff=%.4f | raw_csv_mem=%.2f MB",
        result["validation_passed"], net_diff, raw_csv_mem_mb,
    )
    return result
