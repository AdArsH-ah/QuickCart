"""Extension 1: Slowly Changing Dimension Type 2 (SCD2) for Customer Dimension.

Tracks historical changes to tracked customer attributes (city, customer_segment, email)
using effective_from, effective_to, is_current, and SHA-256 record hashes.
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import Dict

from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from src.utils.logger import get_logger

logger = get_logger("quickcart.scd2")

TRACKED_COLS = ["city", "customer_segment", "email", "customer_name"]
OPEN_END_DATE = "9999-12-31"


def _with_attr_hash(df: DataFrame) -> DataFrame:
    return df.withColumn(
        "attr_hash",
        F.sha2(F.concat_ws("||", *[F.coalesce(F.col(c), F.lit("<NULL>")) for c in TRACKED_COLS]), 256),
    )


def initialize_scd2_customers(customers_df: DataFrame, effective_date: str) -> DataFrame:
    """Create initial SCD Type 2 customer dimension table from Batch 1 clean customers."""
    eff_dt = F.to_date(F.lit(effective_date))
    end_dt = F.to_date(F.lit(OPEN_END_DATE))
    dim = (
        _with_attr_hash(customers_df.dropDuplicates(["customer_id"]))
        .select(
            "customer_id", "customer_name", "email", "city", "customer_segment", "registration_date", "attr_hash"
        )
        .withColumn("effective_from", eff_dt)
        .withColumn("effective_to", end_dt)
        .withColumn("is_current", F.lit(True))
        .withColumn("version", F.lit(1))
    )
    logger.info("Initialized SCD2 customer dimension with %d current rows (effective_from=%s)", dim.count(), effective_date)
    return dim


def apply_scd2_merge(
    existing_dim_df: DataFrame,
    incoming_customers_df: DataFrame,
    batch_effective_date: str,
) -> tuple[DataFrame, Dict[str, int]]:
    """Merge an incoming customer snapshot into the existing SCD2 dimension."""
    eff_date = date.fromisoformat(batch_effective_date)
    prev_date = (eff_date - timedelta(days=1)).isoformat()

    incoming = _with_attr_hash(incoming_customers_df.dropDuplicates(["customer_id"])).select(
        "customer_id", "customer_name", "email", "city", "customer_segment", "registration_date", "attr_hash"
    )

    historical_rows = existing_dim_df.filter(~F.col("is_current"))
    current_rows = existing_dim_df.filter(F.col("is_current"))

    joined = current_rows.alias("cur").join(incoming.alias("inc"), on="customer_id", how="full_outer")

    # 1. Unchanged existing customers (or absent from incremental snapshot)
    unchanged = (
        joined.filter(
            F.col("cur.customer_id").isNotNull()
            & (F.col("inc.customer_id").isNull() | (F.col("cur.attr_hash") == F.col("inc.attr_hash")))
        )
        .select(
            F.col("cur.customer_id").alias("customer_id"),
            F.col("cur.customer_name").alias("customer_name"),
            F.col("cur.email").alias("email"),
            F.col("cur.city").alias("city"),
            F.col("cur.customer_segment").alias("customer_segment"),
            F.col("cur.registration_date").alias("registration_date"),
            F.col("cur.attr_hash").alias("attr_hash"),
            F.col("cur.effective_from").alias("effective_from"),
            F.col("cur.effective_to").alias("effective_to"),
            F.col("cur.is_current").alias("is_current"),
            F.col("cur.version").alias("version"),
        )
    )

    # 2. Expired versions for changed customers
    expired = (
        joined.filter(
            F.col("cur.customer_id").isNotNull()
            & F.col("inc.customer_id").isNotNull()
            & (F.col("cur.attr_hash") != F.col("inc.attr_hash"))
        )
        .select(
            F.col("cur.customer_id").alias("customer_id"),
            F.col("cur.customer_name").alias("customer_name"),
            F.col("cur.email").alias("email"),
            F.col("cur.city").alias("city"),
            F.col("cur.customer_segment").alias("customer_segment"),
            F.col("cur.registration_date").alias("registration_date"),
            F.col("cur.attr_hash").alias("attr_hash"),
            F.col("cur.effective_from").alias("effective_from"),
            F.to_date(F.lit(prev_date)).alias("effective_to"),
            F.lit(False).alias("is_current"),
            F.col("cur.version").alias("version"),
        )
    )

    # 3. New versions for changed customers
    changed_new = (
        joined.filter(
            F.col("cur.customer_id").isNotNull()
            & F.col("inc.customer_id").isNotNull()
            & (F.col("cur.attr_hash") != F.col("inc.attr_hash"))
        )
        .select(
            F.col("inc.customer_id").alias("customer_id"),
            F.col("inc.customer_name").alias("customer_name"),
            F.col("inc.email").alias("email"),
            F.col("inc.city").alias("city"),
            F.col("inc.customer_segment").alias("customer_segment"),
            F.col("inc.registration_date").alias("registration_date"),
            F.col("inc.attr_hash").alias("attr_hash"),
            F.to_date(F.lit(batch_effective_date)).alias("effective_from"),
            F.to_date(F.lit(OPEN_END_DATE)).alias("effective_to"),
            F.lit(True).alias("is_current"),
            (F.col("cur.version") + F.lit(1)).alias("version"),
        )
    )

    # 4. Brand-new customers
    brand_new = (
        joined.filter(F.col("cur.customer_id").isNull() & F.col("inc.customer_id").isNotNull())
        .select(
            F.col("inc.customer_id").alias("customer_id"),
            F.col("inc.customer_name").alias("customer_name"),
            F.col("inc.email").alias("email"),
            F.col("inc.city").alias("city"),
            F.col("inc.customer_segment").alias("customer_segment"),
            F.col("inc.registration_date").alias("registration_date"),
            F.col("inc.attr_hash").alias("attr_hash"),
            F.to_date(F.lit(batch_effective_date)).alias("effective_from"),
            F.to_date(F.lit(OPEN_END_DATE)).alias("effective_to"),
            F.lit(True).alias("is_current"),
            F.lit(1).alias("version"),
        )
    )

    expired.cache()
    brand_new.cache()
    stats = {
        "previous_total_rows": existing_dim_df.count(),
        "changed_customers_updated": expired.count(),
        "new_customers_inserted": brand_new.count(),
    }

    merged = (
        historical_rows
        .unionByName(unchanged)
        .unionByName(expired)
        .unionByName(changed_new)
        .unionByName(brand_new)
    )
    stats["updated_total_rows"] = merged.count()
    logger.info("SCD2 merge complete: %s", stats)
    return merged, stats
