"""Stage 8: Business Analytics Reports (#1 through #10) via PySpark DataFrames & Spark SQL."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from src.transformations.windows import build_all_window_outputs
from src.utils.logger import get_logger

logger = get_logger("quickcart.reports")


def _write_csv_report(df: DataFrame, output_dir: Path, name: str) -> None:
    target = output_dir / f"{name}_csv"
    df.coalesce(1).write.mode("overwrite").option("header", "true").csv(str(target))


def generate_business_reports(
    spark: SparkSession,
    enriched_df: DataFrame,
    unmatched_payments_df: DataFrame,
    orders_missing_payment_df: DataFrame,
    output_dir: str | Path,
) -> Dict[str, Any]:
    """Generate Reports #1–#10 using both DataFrame API and Spark SQL."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Register temporary SQL views for Spark SQL queries
    enriched_df.createOrReplaceTempView("qc_orders")
    unmatched_payments_df.createOrReplaceTempView("qc_unmatched_payments")
    orders_missing_payment_df.createOrReplaceTempView("qc_missing_payments")

    # Window outputs cover Reports #1 (with running total), #5, #6, and part of #7
    win_outputs = build_all_window_outputs(enriched_df)

    # Report 1: Daily net sales summary (with cumulative running revenue)
    daily_sales = win_outputs["running_daily_revenue"]

    # Report 2: Monthly net sales summary (Spark SQL)
    monthly_sales = spark.sql("""
        SELECT
            order_month,
            COUNT(order_id) AS order_count,
            COUNT(DISTINCT customer_id) AS unique_customers,
            SUM(quantity) AS total_units,
            ROUND(SUM(gross_amount), 2) AS gross_revenue,
            ROUND(SUM(discount_amount), 2) AS total_discount,
            ROUND(SUM(net_sales), 2) AS net_sales,
            ROUND(AVG(net_sales), 2) AS avg_order_value
        FROM qc_orders
        GROUP BY order_month
        ORDER BY order_month
    """)

    # Report 3: Revenue by product category (Spark SQL)
    revenue_by_category = spark.sql("""
        SELECT
            category,
            COUNT(order_id) AS order_count,
            SUM(quantity) AS units_sold,
            ROUND(SUM(gross_amount), 2) AS gross_revenue,
            ROUND(SUM(discount_amount), 2) AS total_discount,
            ROUND(SUM(net_sales), 2) AS net_sales,
            ROUND(SUM(net_sales) * 100.0 / SUM(SUM(net_sales)) OVER (), 2) AS revenue_share_pct
        FROM qc_orders
        GROUP BY category
        ORDER BY net_sales DESC
    """)

    # Report 4: Revenue by sales channel (DataFrame API)
    total_net = enriched_df.agg(F.sum("net_sales")).first()[0] or 1.0
    revenue_by_channel = (
        enriched_df.groupBy("channel")
        .agg(
            F.count("order_id").alias("order_count"),
            F.countDistinct("customer_id").alias("unique_customers"),
            F.round(F.sum("gross_amount"), 2).alias("gross_revenue"),
            F.round(F.sum("net_sales"), 2).alias("net_sales"),
            F.round(F.avg("net_sales"), 2).alias("avg_order_value"),
        )
        .withColumn("revenue_share_pct", F.round(F.col("net_sales") * 100.0 / F.lit(float(total_net)), 2))
        .orderBy(F.desc("net_sales"))
    )

    # Report 5 & 6: Top 10 products/category & Top 10 customers/city
    top_products = win_outputs["top_products_per_category"]
    top_customers = win_outputs["top_customers_per_city"]

    # Report 7: Customer order count, total spend, and latest order date
    customer_summary = (
        win_outputs["latest_order_per_customer"]
        .select(
            "customer_id",
            "customer_name",
            "city",
            "customer_segment",
            "customer_order_count",
            "customer_lifetime_spend",
            "is_repeat_customer",
            "latest_order_id",
            "latest_order_date",
        )
    )

    # Report 8: Payment status summary (Spark SQL)
    payment_status_summary = spark.sql("""
        SELECT
            payment_status_primary AS payment_status,
            COUNT(order_id) AS order_count,
            ROUND(SUM(net_sales), 2) AS order_net_sales,
            ROUND(SUM(total_paid_amount), 2) AS total_paid_amount,
            ROUND(COUNT(order_id) * 100.0 / SUM(COUNT(order_id)) OVER (), 2) AS order_share_pct
        FROM qc_orders
        GROUP BY payment_status_primary
        ORDER BY order_count DESC
    """)

    # Report 9: Missing and unmatched payment report
    missing_pay_tagged = orders_missing_payment_df.select(
        F.lit("ORDER_MISSING_PAYMENT").alias("issue_type"),
        "order_id",
        F.col("order_date").cast("string").alias("event_date"),
        F.lit(None).cast("double").alias("payment_amount"),
        F.lit("MISSING").alias("payment_status"),
    )
    orphan_pay_tagged = unmatched_payments_df.select(
        F.lit("ORPHAN_PAYMENT_NO_ORDER").alias("issue_type"),
        "order_id",
        F.col("payment_date").cast("string").alias("event_date"),
        F.col("payment_amount"),
        "payment_status",
    )
    unmatched_payment_report = missing_pay_tagged.unionByName(orphan_pay_tagged)

    # Report 10: Delivery duration and delivery-status summary (Spark SQL)
    delivery_summary = spark.sql("""
        SELECT
            delivery_status,
            COUNT(order_id) AS order_count,
            ROUND(AVG(delivery_days), 2) AS avg_delivery_days,
            MIN(delivery_days) AS min_delivery_days,
            MAX(delivery_days) AS max_delivery_days,
            ROUND(PERCENTILE_APPROX(delivery_days, 0.90), 2) AS p90_delivery_days
        FROM qc_orders
        GROUP BY delivery_status
        ORDER BY order_count DESC
    """)

    reports = {
        "01_daily_net_sales": daily_sales,
        "02_monthly_net_sales": monthly_sales,
        "03_revenue_by_category": revenue_by_category,
        "04_revenue_by_channel": revenue_by_channel,
        "05_top10_products_by_category": top_products,
        "06_top10_customers_by_city": top_customers,
        "07_customer_summary": customer_summary,
        "08_payment_status_summary": payment_status_summary,
        "09_missing_unmatched_payments": unmatched_payment_report,
        "10_delivery_summary": delivery_summary,
    }

    for name, df in reports.items():
        _write_csv_report(df, out, name)

    # Collect executive KPIs JSON snapshot
    kpi_row = spark.sql("""
        SELECT
            COUNT(order_id) AS total_orders,
            COUNT(DISTINCT customer_id) AS unique_customers,
            COUNT(DISTINCT product_id) AS unique_products,
            ROUND(SUM(gross_amount), 2) AS total_gross_revenue,
            ROUND(SUM(discount_amount), 2) AS total_discounts,
            ROUND(SUM(net_sales), 2) AS total_net_sales,
            ROUND(AVG(net_sales), 2) AS avg_order_value,
            ROUND(AVG(CASE WHEN is_repeat_customer THEN 1.0 ELSE 0.0 END) * 100.0, 2) AS repeat_customer_order_pct,
            ROUND(AVG(delivery_days), 2) AS overall_avg_delivery_days
        FROM qc_orders
    """).first().asDict()

    summary_payload = {
        "kpis": kpi_row,
        "monthly_sales": [r.asDict() for r in monthly_sales.collect()],
        "revenue_by_category": [r.asDict() for r in revenue_by_category.collect()],
        "revenue_by_channel": [r.asDict() for r in revenue_by_channel.collect()],
        "payment_status_summary": [r.asDict() for r in payment_status_summary.collect()],
        "delivery_summary": [r.asDict() for r in delivery_summary.collect()],
        "unmatched_payment_counts": {
            "orders_missing_payment": orders_missing_payment_df.count(),
            "orphan_payments_no_order": unmatched_payments_df.count(),
        },
        "report_files": sorted(reports.keys()),
    }

    with (out / "executive_summary.json").open("w", encoding="utf-8") as fh:
        json.dump(summary_payload, fh, indent=2, default=str)

    logger.info("Generated all 10 business analytics reports in %s", out)
    return summary_payload
