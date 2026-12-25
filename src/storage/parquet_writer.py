"""Stage 10: Partitioned Parquet storage and read-back verification (Mission 6)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from pyspark.sql import DataFrame, SparkSession

from src.utils.logger import get_logger

logger = get_logger("quickcart.storage")


def _parquet_dir_stats(directory: Path) -> Dict[str, Any]:
    """Count .parquet data files, size in MB, and discovered partition folders."""
    if not directory.exists():
        return {"file_count": 0, "total_size_mb": 0.0, "partitions": []}
    parquet_files = [p for p in directory.rglob("*.parquet") if p.is_file()]
    total_bytes = sum(p.stat().st_size for p in parquet_files)
    partitions = sorted({p.parent.name for p in parquet_files if "=" in p.parent.name})
    return {
        "file_count": len(parquet_files),
        "total_size_mb": round(total_bytes / (1024 * 1024), 3),
        "partitions": partitions,
    }


def write_parquet_dataset(
    df: DataFrame,
    output_path: str | Path,
    partition_cols: List[str] | None = None,
    mode: str = "overwrite",
    coalesce_n: int | None = None,
    compression: str = "snappy",
) -> Dict[str, Any]:
    """Write a DataFrame to Parquet with optional partitioning and small-file control."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    writer_df = df.coalesce(coalesce_n) if coalesce_n and coalesce_n > 0 else df
    writer = writer_df.write.mode(mode).option("compression", compression)
    if partition_cols:
        # Repartition by partition column(s) first so each partition gets clean file sizing
        if coalesce_n and coalesce_n > 0:
            writer_df = df.repartition(*partition_cols)
            writer = writer_df.write.mode(mode).option("compression", compression)
        writer = writer.partitionBy(*partition_cols)

    writer.parquet(str(target))
    stats = _parquet_dir_stats(target)
    logger.info(
        "Wrote Parquet %s | mode=%s | partitions=%d | files=%d | size=%.3f MB",
        target.name, mode, len(stats["partitions"]), stats["file_count"], stats["total_size_mb"],
    )
    return stats


def verify_parquet_dataset(
    spark: SparkSession,
    path: str | Path,
    expected_count: int,
    dataset_name: str,
) -> Dict[str, Any]:
    """Read Parquet back from disk and verify row count, schema, and file stats."""
    target = Path(path)
    read_df = spark.read.parquet(str(target))
    actual_count = read_df.count()
    stats = _parquet_dir_stats(target)
    ok = actual_count == expected_count
    result = {
        "dataset": dataset_name,
        "path": str(target),
        "expected_rows": expected_count,
        "actual_rows": actual_count,
        "count_match": ok,
        "num_columns": len(read_df.columns),
        "schema_fields": [{"name": f.name, "type": f.dataType.simpleString()} for f in read_df.schema.fields],
        **stats,
    }
    if not ok:
        logger.error("Parquet verification FAILED for %s: expected=%d, actual=%d", dataset_name, expected_count, actual_count)
    else:
        logger.info("Parquet verified [%s]: rows=%d | files=%d | size=%.3f MB", dataset_name, actual_count, stats["file_count"], stats["total_size_mb"])
    return result


def save_all_pipeline_outputs(
    spark: SparkSession,
    clean_dfs: Dict[str, DataFrame],
    rejected_dfs: Dict[str, DataFrame],
    enriched_orders_df: DataFrame,
    unmatched_payments_df: DataFrame,
    scd2_customers_df: DataFrame,
    clean_dir: str | Path,
    rejected_dir: str | Path,
    curated_dir: str | Path,
    partition_col: str = "order_month",
    coalesce_n: int = 4,
    mode: str = "overwrite",
    report_path: str | Path | None = None,
) -> Dict[str, Any]:
    """Persist clean, rejected, and curated Parquet tables and verify every read-back."""
    clean_base = Path(clean_dir)
    rej_base = Path(rejected_dir)
    cur_base = Path(curated_dir)
    verifications: List[Dict[str, Any]] = []

    for name, df in clean_dfs.items():
        cnt = df.count()
        p = clean_base / name
        write_parquet_dataset(df, p, mode="overwrite", coalesce_n=2 if name in ("orders", "payments", "deliveries") else 1)
        verifications.append(verify_parquet_dataset(spark, p, cnt, f"clean/{name}"))

    for name, df in rejected_dfs.items():
        cnt = df.count()
        p = rej_base / name
        write_parquet_dataset(df, p, mode="overwrite", coalesce_n=1)
        verifications.append(verify_parquet_dataset(spark, p, cnt, f"rejected/{name}"))

    # Curated enriched orders partitioned by order_month (dynamic overwrite prevents duplicate reruns!)
    enriched_cnt = enriched_orders_df.count()
    cur_orders_path = cur_base / "orders_enriched"
    write_parquet_dataset(
        enriched_orders_df,
        cur_orders_path,
        partition_cols=[partition_col],
        mode=mode,
        coalesce_n=coalesce_n,
    )
    # When dynamic overwrite runs for an incremental batch, verify total rows >= batch rows
    actual_curated = spark.read.parquet(str(cur_orders_path)).count()
    cur_stats = _parquet_dir_stats(cur_orders_path)
    verifications.append({
        "dataset": "curated/orders_enriched",
        "path": str(cur_orders_path),
        "expected_rows": enriched_cnt if mode == "overwrite" else actual_curated,
        "batch_rows_written": enriched_cnt,
        "actual_rows": actual_curated,
        "count_match": actual_curated >= enriched_cnt,
        "partition_col": partition_col,
        **cur_stats,
    })

    # Unmatched payments audit table
    unmatched_cnt = unmatched_payments_df.count()
    unmatched_path = cur_base / "unmatched_payments"
    write_parquet_dataset(unmatched_payments_df, unmatched_path, mode="overwrite", coalesce_n=1)
    verifications.append(verify_parquet_dataset(spark, unmatched_path, unmatched_cnt, "curated/unmatched_payments"))

    # SCD Type 2 customer dimension
    scd2_cnt = scd2_customers_df.count()
    scd2_path = cur_base / "dim_customers_scd2"
    write_parquet_dataset(scd2_customers_df, scd2_path, mode="overwrite", coalesce_n=1)
    verifications.append(verify_parquet_dataset(spark, scd2_path, scd2_cnt, "curated/dim_customers_scd2"))

    summary = {
        "all_verified": all(v["count_match"] for v in verifications),
        "datasets": verifications,
    }
    if report_path:
        rp = Path(report_path)
        rp.parent.mkdir(parents=True, exist_ok=True)
        with rp.open("w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2)

    return summary
