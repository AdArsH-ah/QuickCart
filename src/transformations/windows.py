"""Stage 7: Window function analytics (Mission 5).

Implements all four required window-based computations using partitionBy() and orderBy():
1. Top N products by net sales within each category.
2. Top N customers by spend within each city.
3. Running (cumulative) daily revenue + 7-day rolling average.
4. Latest order for each customer.
"""

from __future__ import annotations

from typing import Dict

from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql.window import Window

from src.utils.logger import get_logger

logger = get_logger("quickcart.windows")


def top_products_by_category(enriched_df: DataFrame, top_n: int = 10) -> DataFrame:
    """Rank top N products by net sales within each product category."""
    prod_agg = (
        enriched_df.groupBy("category", "product_id", "product_name", "brand")
        .agg(
            F.count("order_id").alias("order_count"),
            F.sum("quantity").alias("units_sold"),
            F.round(F.sum("net_sales"), 2).alias("total_net_sales"),
        )
    )
    win = Window.partitionBy("category").orderBy(F.col("total_net_sales").desc(), F.col("product_id").asc())
    return (
        prod_agg
        .withColumn("rank_in_category", F.dense_rank().over(win))
        .filter(F.col("rank_in_category") <= top_n)
        .orderBy("category", "rank_in_category")
    )


def top_customers_by_city(enriched_df: DataFrame, top_n: int = 10) -> DataFrame:
    """Rank top N customers by total net spend within each city."""
    cust_agg = (
        enriched_df.groupBy("city", "customer_id", "customer_name", "customer_segment")
        .agg(
            F.count("order_id").alias("order_count"),
            F.round(F.sum("net_sales"), 2).alias("total_spend"),
            F.max("order_date").alias("latest_order_date"),
        )
    )
    win = Window.partitionBy("city").orderBy(F.col("total_spend").desc(), F.col("customer_id").asc())
    return (
        cust_agg
        .withColumn("rank_in_city", F.dense_rank().over(win))
        .filter(F.col("rank_in_city") <= top_n)
        .orderBy("city", "rank_in_city")
    )


def running_daily_revenue(enriched_df: DataFrame) -> DataFrame:
    """Compute daily net sales, cumulative running revenue, and 7-day moving average."""
    daily = (
        enriched_df.groupBy("order_date")
        .agg(
            F.count("order_id").alias("order_count"),
            F.round(F.sum("gross_amount"), 2).alias("gross_revenue"),
            F.round(F.sum("discount_amount"), 2).alias("total_discount"),
            F.round(F.sum("net_sales"), 2).alias("daily_net_sales"),
        )
    )
    cum_win = Window.orderBy("order_date").rowsBetween(Window.unboundedPreceding, Window.currentRow)
    ma7_win = Window.orderBy("order_date").rowsBetween(-6, 0)
    return (
        daily
        .withColumn("running_net_revenue", F.round(F.sum("daily_net_sales").over(cum_win), 2))
        .withColumn("moving_avg_7d", F.round(F.avg("daily_net_sales").over(ma7_win), 2))
        .orderBy("order_date")
    )


def latest_order_per_customer(enriched_df: DataFrame) -> DataFrame:
    """Extract the most recent order for each customer using row_number()."""
    win = Window.partitionBy("customer_id").orderBy(F.col("order_date").desc(), F.col("order_id").desc())
    return (
        enriched_df
        .withColumn("__rn", F.row_number().over(win))
        .filter(F.col("__rn") == 1)
        .select(
            "customer_id",
            "customer_name",
            "city",
            "customer_segment",
            F.col("order_id").alias("latest_order_id"),
            F.col("order_date").alias("latest_order_date"),
            F.col("category").alias("latest_category"),
            F.col("net_sales").alias("latest_order_net_sales"),
            "customer_order_count",
            "customer_lifetime_spend",
            "is_repeat_customer",
        )
        .orderBy(F.col("customer_lifetime_spend").desc())
    )


def build_all_window_outputs(enriched_df: DataFrame) -> Dict[str, DataFrame]:
    """Run all 4 required window-function queries and return them keyed by name."""
    logger.info("Computing all window function analytics...")
    return {
        "top_products_per_category": top_products_by_category(enriched_df, 10),
        "top_customers_per_city": top_customers_by_city(enriched_df, 10),
        "running_daily_revenue": running_daily_revenue(enriched_df),
        "latest_order_per_customer": latest_order_per_customer(enriched_df),
    }
