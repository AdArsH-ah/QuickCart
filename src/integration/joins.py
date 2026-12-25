"""Stage 5: Multi-source integration with row-multiplication prevention (Mission 3).

Pre-aggregates one-to-many child tables (payments and deliveries) to order_id grain
before joining onto orders, preserving unmatched records for audit and reporting.
"""

from __future__ import annotations

from typing import Any, Dict

from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql.window import Window

from src.utils.logger import get_logger

logger = get_logger("quickcart.joins")


def aggregate_payments_to_order_grain(payments_df: DataFrame) -> DataFrame:
    """Roll up split/multiple payments to one row per order_id to prevent row multiplication."""
    status_priority = (
        F.when(F.col("payment_status") == "SUCCESS", 1)
        .when(F.col("payment_status") == "PENDING", 2)
        .when(F.col("payment_status") == "REFUNDED", 3)
        .otherwise(4)
    )
    ranked_win = Window.partitionBy("order_id").orderBy(
        status_priority.asc(), F.col("payment_date").desc_nulls_last(), F.col("payment_id").desc()
    )
    primary_pay = (
        payments_df
        .withColumn("__rn", F.row_number().over(ranked_win))
        .filter(F.col("__rn") == 1)
        .select(
            "order_id",
            F.col("payment_status").alias("payment_status_primary"),
            F.col("payment_method").alias("payment_method_primary"),
            F.col("payment_date").alias("payment_date_latest"),
        )
    )
    agg_pay = (
        payments_df.groupBy("order_id").agg(
            F.count(F.lit(1)).alias("payment_count"),
            F.round(F.sum("payment_amount"), 2).alias("total_paid_amount"),
            F.sum(F.when(F.col("payment_status") == "SUCCESS", F.col("payment_amount")).otherwise(F.lit(0.0))).alias(
                "successful_paid_amount"
            ),
        )
    )
    return agg_pay.join(primary_pay, on="order_id", how="inner")


def aggregate_deliveries_to_order_grain(deliveries_df: DataFrame) -> DataFrame:
    """Select the canonical latest/delivered fulfillment row per order_id."""
    status_priority = (
        F.when(F.col("delivery_status") == "DELIVERED", 1)
        .when(F.col("delivery_status") == "RETURNED", 2)
        .when(F.col("delivery_status") == "DELAYED", 3)
        .when(F.col("delivery_status") == "IN_TRANSIT", 4)
        .otherwise(5)
    )
    del_win = Window.partitionBy("order_id").orderBy(
        status_priority.asc(),
        F.col("delivery_date").desc_nulls_last(),
        F.col("dispatch_date").desc_nulls_last(),
        F.col("delivery_id").desc(),
    )
    attempt_counts = deliveries_df.groupBy("order_id").agg(F.count(F.lit(1)).alias("delivery_attempt_count"))
    canonical = (
        deliveries_df
        .withColumn("__rn", F.row_number().over(del_win))
        .filter(F.col("__rn") == 1)
        .select(
            "order_id",
            "delivery_id",
            "dispatch_date",
            "delivery_date",
            "delivery_status",
            "courier_partner",
        )
    )
    return canonical.join(attempt_counts, on="order_id", how="inner")


def integrate_order_datasets(clean_dfs: Dict[str, DataFrame]) -> Dict[str, Any]:
    """Join orders with customers, products, payments, and deliveries safely.

    Returns dict containing:
      - integrated_df: one row per clean order_id (verified against row multiplication)
      - unmatched_payments_df: payments with no matching clean order
      - orders_missing_payment_df: clean orders lacking any payment record
      - orders_missing_delivery_df: clean orders lacking any delivery record
      - join_metrics: counts verifying zero unexpected row multiplication
    """
    orders = clean_dfs["orders"].select(
        "order_id", "order_date", "customer_id", "product_id",
        "quantity", "unit_price", "discount", "channel",
        F.col("city").alias("order_city"),
        F.col("quality_issue").alias("order_quality_issue"),
    )
    customers = clean_dfs["customers"].select(
        "customer_id", "customer_name", "email",
        F.col("city").alias("customer_city"),
        "customer_segment", "registration_date",
    )
    products = clean_dfs["products"].select(
        "product_id", "product_name", "category", "brand", "list_price", "active_flag"
    )
    payments = clean_dfs["payments"]
    deliveries = clean_dfs["deliveries"]

    orders_count = orders.count()

    # Pre-aggregate child tables to order_id grain
    payments_agg = aggregate_payments_to_order_grain(payments)
    deliveries_agg = aggregate_deliveries_to_order_grain(deliveries)

    # Identify unmatched records before/alongside integration
    unmatched_payments = payments.join(orders.select("order_id"), on="order_id", how="left_anti")

    integrated = (
        orders
        .join(F.broadcast(customers), on="customer_id", how="left")
        .join(F.broadcast(products), on="product_id", how="left")
        .join(payments_agg, on="order_id", how="left")
        .join(deliveries_agg, on="order_id", how="left")
        .withColumn("city", F.coalesce(F.nullif("order_city", F.lit("Unknown")), "customer_city", F.lit("Unknown")))
        .withColumn("has_customer_match", F.col("customer_name").isNotNull())
        .withColumn("has_product_match", F.col("category").isNotNull())
        .withColumn("has_payment", F.col("payment_count").isNotNull())
        .withColumn("has_delivery", F.col("delivery_id").isNotNull())
        .withColumn("payment_count", F.coalesce(F.col("payment_count"), F.lit(0)))
        .withColumn("total_paid_amount", F.round(F.coalesce(F.col("total_paid_amount"), F.lit(0.0)), 2))
        .withColumn("successful_paid_amount", F.round(F.coalesce(F.col("successful_paid_amount"), F.lit(0.0)), 2))
        .withColumn("payment_status_primary", F.coalesce(F.col("payment_status_primary"), F.lit("MISSING")))
        .withColumn("payment_method_primary", F.coalesce(F.col("payment_method_primary"), F.lit("MISSING")))
        .withColumn("delivery_status", F.coalesce(F.col("delivery_status"), F.lit("MISSING")))
        .withColumn("delivery_attempt_count", F.coalesce(F.col("delivery_attempt_count"), F.lit(0)))
        .withColumn("courier_partner", F.coalesce(F.col("courier_partner"), F.lit("UNASSIGNED")))
        .drop("order_city")
    )

    integrated_count = integrated.count()
    unmatched_pay_count = unmatched_payments.count()
    missing_pay_df = integrated.filter(~F.col("has_payment")).select("order_id", "order_date", "customer_id", "channel", "city")
    missing_del_df = integrated.filter(~F.col("has_delivery")).select("order_id", "order_date", "customer_id", "channel", "city")
    missing_pay_count = missing_pay_df.count()
    missing_del_count = missing_del_df.count()

    # Check row-multiplication invariant
    row_multiplication_detected = integrated_count != orders_count
    if row_multiplication_detected:
        logger.error("ROW MULTIPLICATION DETECTED: orders=%d vs integrated=%d", orders_count, integrated_count)
    else:
        logger.info(
            "Integration verified (no row multiplication): orders=%d, integrated=%d, "
            "unmatched_payments=%d, missing_payment_orders=%d, missing_delivery_orders=%d",
            orders_count, integrated_count, unmatched_pay_count, missing_pay_count, missing_del_count,
        )

    return {
        "integrated_df": integrated,
        "unmatched_payments_df": unmatched_payments,
        "orders_missing_payment_df": missing_pay_df,
        "orders_missing_delivery_df": missing_del_df,
        "join_metrics": {
            "clean_orders_input": orders_count,
            "integrated_rows": integrated_count,
            "row_multiplication_prevented": not row_multiplication_detected,
            "payments_input_rows": payments.count(),
            "payments_distinct_orders": payments_agg.count(),
            "deliveries_input_rows": deliveries.count(),
            "deliveries_distinct_orders": deliveries_agg.count(),
            "unmatched_payments_count": unmatched_pay_count,
            "orders_missing_payment_count": missing_pay_count,
            "orders_missing_delivery_count": missing_del_count,
        },
    }
