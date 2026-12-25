"""Stage 9: Spark optimization primitives (Mission 7, Extensions 3 & 4).

Includes:
- Column pruning and early predicate pushdown helpers.
- Broadcast join helper.
- Key-salted 2-phase aggregation for data skew mitigation (Extension 3).
- Cache/persist context helper (Extension 4).
"""

from __future__ import annotations

from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.storagelevel import StorageLevel


def pruned_broadcast_join(
    orders_df: DataFrame,
    customers_df: DataFrame,
    products_df: DataFrame,
    filter_channel: str | None = None,
) -> DataFrame:
    """Apply early filtering, column pruning, and broadcast hash joins."""
    o = orders_df.select("order_id", "order_date", "customer_id", "product_id", "quantity", "unit_price", "discount", "channel", "city")
    if filter_channel:
        o = o.filter(F.col("channel") == filter_channel)

    c = customers_df.select("customer_id", "customer_segment")
    p = products_df.select("product_id", "category", "brand")

    return (
        o.join(F.broadcast(c), on="customer_id", how="left")
        .join(F.broadcast(p), on="product_id", how="left")
        .withColumn("net_sales", (F.col("quantity") * F.col("unit_price")) - F.col("discount"))
    )


def salted_city_aggregation(orders_df: DataFrame, key_col: str = "city", num_salts: int = 8) -> DataFrame:
    """Extension 3: Mitigate hot-key skew via 2-phase salted aggregation.

    Phase 1: Append random salt [0, num_salts - 1] to key_col to spread hot keys
             (e.g., Mumbai & Bengaluru) evenly across executors/partitions.
    Phase 2: Re-aggregate partial sums/counts back to the true business key.
    """
    salted = orders_df.withColumn(
        "__salt", (F.rand(seed=42) * num_salts).cast("int")
    )
    phase1 = (
        salted.groupBy(key_col, "__salt")
        .agg(
            F.count(F.lit(1)).alias("partial_orders"),
            F.sum("net_sales").alias("partial_net_sales"),
            F.sum("quantity").alias("partial_units"),
        )
    )
    phase2 = (
        phase1.groupBy(key_col)
        .agg(
            F.sum("partial_orders").alias("order_count"),
            F.round(F.sum("partial_net_sales"), 2).alias("total_net_sales"),
            F.sum("partial_units").alias("total_units"),
        )
        .orderBy(F.desc("total_net_sales"))
    )
    return phase2


def persist_reused_dataframe(df: DataFrame, level: StorageLevel = StorageLevel.MEMORY_AND_DISK) -> DataFrame:
    """Extension 4: Persist and materialize a frequently reused DataFrame."""
    persisted = df.persist(level)
    persisted.count()  # Materialize cache once so subsequent actions avoid recomputation
    return persisted
