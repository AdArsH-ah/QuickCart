"""Stages 2 & 3: Distributed CSV ingestion and schema/null profiling (Mission 1)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from src.ingestion.schemas import CORRUPT_COL, RAW_SCHEMAS
from src.utils.logger import get_logger

logger = get_logger("quickcart.ingest")

DATASET_FILES = {
    "orders": "orders.csv",
    "customers": "customers.csv",
    "products": "products.csv",
    "payments": "payments.csv",
    "deliveries": "deliveries.csv",
}


def read_csv_with_schema(
    spark: SparkSession,
    file_path: str | Path,
    dataset_name: str,
) -> DataFrame:
    """Read a CSV file using its explicit raw schema in PERMISSIVE mode."""
    if dataset_name not in RAW_SCHEMAS:
        raise ValueError(f"Unknown dataset '{dataset_name}'. Expected one of {list(RAW_SCHEMAS)}")

    schema = RAW_SCHEMAS[dataset_name]
    df = (
        spark.read
        .option("header", "true")
        .option("mode", "PERMISSIVE")
        .option("columnNameOfCorruptRecord", CORRUPT_COL)
        .option("nullValue", "")
        .schema(schema)
        .csv(str(file_path))
    )
    logger.info("Ingested '%s' from %s with explicit schema (%d cols)", dataset_name, file_path, len(df.columns))
    return df


def profile_dataframe(df: DataFrame, dataset_name: str) -> Dict[str, Any]:
    """Compute row count, schema summary, malformed record count, and null counts per column."""
    data_cols = [c for c in df.columns if c != CORRUPT_COL]
    agg_exprs = [F.count(F.lit(1)).alias("__row_count")]
    if CORRUPT_COL in df.columns:
        agg_exprs.append(F.sum(F.when(F.col(CORRUPT_COL).isNotNull(), 1).otherwise(0)).alias("__corrupt_count"))
    for c in data_cols:
        agg_exprs.append(
            F.sum(F.when(F.col(c).isNull() | (F.trim(F.col(c)) == ""), 1).otherwise(0)).alias(f"__null_{c}")
        )

    row = df.agg(*agg_exprs).first().asDict()
    total_rows = int(row["__row_count"] or 0)
    corrupt_rows = int(row.get("__corrupt_count") or 0)
    null_counts = {c: int(row.get(f"__null_{c}") or 0) for c in data_cols}

    return {
        "dataset": dataset_name,
        "row_count": total_rows,
        "corrupt_records": corrupt_rows,
        "columns": [{"name": f.name, "type": f.dataType.simpleString()} for f in df.schema.fields],
        "null_counts": null_counts,
    }


def ingest_all_tables(
    spark: SparkSession,
    raw_dir: str | Path,
    save_profile_path: str | Path | None = None,
) -> tuple[Dict[str, DataFrame], Dict[str, Any]]:
    """Ingest all five QuickCart CSV datasets and produce ingestion profiles."""
    raw_path = Path(raw_dir)
    dfs: Dict[str, DataFrame] = {}
    profiles: Dict[str, Any] = {}

    for name, filename in DATASET_FILES.items():
        csv_path = raw_path / filename
        if not csv_path.exists():
            raise FileNotFoundError(f"Missing required input file: {csv_path}")
        df = read_csv_with_schema(spark, csv_path, name)
        dfs[name] = df
        prof = profile_dataframe(df, name)
        profiles[name] = prof
        logger.info(
            "Profile [%s] rows=%d | corrupt=%d | non_zero_nulls=%s",
            name,
            prof["row_count"],
            prof["corrupt_records"],
            {k: v for k, v in prof["null_counts"].items() if v > 0},
        )

    if save_profile_path:
        out_path = Path(save_profile_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as fh:
            json.dump(profiles, fh, indent=2)

    return dfs, profiles


def get_typed_preview_schema(dataset_name: str) -> str:
    """Return formatted tree string of raw schema for logging/documentation."""
    return RAW_SCHEMAS[dataset_name].treeString()
