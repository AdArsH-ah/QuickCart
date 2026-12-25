"""Stage 6: Advanced financial and customer transformations (Mission 4).

Formula:
  gross_amount    = quantity * unit_price
  discount_amount = discount
  net_sales       = (quantity * unit_price) - discount
"""

from __future__ import annotations

from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql.window import Window

from src.utils.logger import get_logger

logger = get_logger("quickcart.metrics")


def enrich_order_metrics(integrated_df: DataFrame) -> DataFrame:
    """Add core sales, date partition, delivery duration, and customer LTV columns."""
    cust_win = Window.partitionBy("customer_id")

    enriched = (
        integrated_df
        .withColumn("gross_amount", F.round(F.col("quantity") * F.col("unit_price"), 2))
        .withColumn("discount_amount", F.round(F.col("discount"), 2))
        .withColumn("net_sales", F.round((F.col("quantity") * F.col("unit_price")) - F.col("discount"), 2))
        .withColumn("discount_pct", F.round(F.when(F.col("gross_amount") > 0, (F.col("discount_amount") / F.col("gross_amount")) * 100.0).otherwise(F.lit(0.0)), 2))
        .withColumn("order_month", F.date_format(F.col("order_date"), "yyyy-MM"))
        .withColumn("order_year", F.year(F.col("order_date")))
        .withColumn(
            "delivery_days",
            F.when(
                F.col("dispatch_date").isNotNull() & F.col("delivery_date").isNotNull(),
                F.datediff(F.col("delivery_date"), F.col("dispatch_date")),
            ).otherwise(F.lit(None).cast("int")),
        )
        .withColumn("customer_order_count", F.count("order_id").over(cust_win))
        .withColumn("customer_lifetime_spend", F.round(F.sum("net_sales").over(cust_win), 2))
        .withColumn("is_repeat_customer", F.col("customer_order_count") > 1)
    )
    logger.info("Order metrics enrichment completed (gross/discount/net_sales, LTV, repeat indicator, delivery_days).")
    return enriched
