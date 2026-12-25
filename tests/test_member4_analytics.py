"""Unit tests for Member 4: Business Analytics Reports (Spark SQL + DataFrames) & Validation."""

from __future__ import annotations

from datetime import date

from src.analytics.reports import generate_business_reports
from src.integration.joins import integrate_order_datasets
from src.transformations.metrics import enrich_order_metrics


def test_generate_business_reports_creates_all_outputs(spark, tmp_path):
    orders = spark.createDataFrame(
        [
            ("ORD1", date(2025, 1, 1), "C1", "P1", 2, 500.0, 50.0, "Web", "Mumbai", "NONE"),
            ("ORD2", date(2025, 2, 2), "C2", "P2", 1, 300.0, 0.0, "Mobile App", "Delhi", "NONE"),
        ],
        ["order_id", "order_date", "customer_id", "product_id", "quantity", "unit_price", "discount", "channel", "city", "quality_issue"],
    )
    customers = spark.createDataFrame(
        [
            ("C1", "Aarav", "a@x.com", "Mumbai", "VIP", date(2024, 1, 1), "NONE"),
            ("C2", "Priya", "p@x.com", "Delhi", "Consumer", date(2024, 2, 1), "NONE"),
        ],
        ["customer_id", "customer_name", "email", "city", "customer_segment", "registration_date", "quality_issue"],
    )
    products = spark.createDataFrame(
        [
            ("P1", "Laptop", "Electronics", "NovaTech", 500.0, "Y", "NONE"),
            ("P2", "Shirt", "Fashion", "UrbanThread", 300.0, "Y", "NONE"),
        ],
        ["product_id", "product_name", "category", "brand", "list_price", "active_flag", "quality_issue"],
    )
    payments = spark.createDataFrame(
        [
            ("PAY1", "ORD1", date(2025, 1, 1), "UPI", 950.0, "SUCCESS", "NONE"),
            ("PAY_O", "ORD_ORPHAN", date(2025, 1, 5), "COD", 100.0, "FAILED", "NONE"),
        ],
        ["payment_id", "order_id", "payment_date", "payment_method", "payment_amount", "payment_status", "quality_issue"],
    )
    deliveries = spark.createDataFrame(
        [("DEL1", "ORD1", date(2025, 1, 1), date(2025, 1, 4), "DELIVERED", "QuickExpress", "NONE")],
        ["delivery_id", "order_id", "dispatch_date", "delivery_date", "delivery_status", "courier_partner", "quality_issue"],
    )

    join_res = integrate_order_datasets(
        {"orders": orders, "customers": customers, "products": products, "payments": payments, "deliveries": deliveries}
    )
    enriched = enrich_order_metrics(join_res["integrated_df"])
    out_dir = tmp_path / "analytics"
    summary = generate_business_reports(
        spark=spark,
        enriched_df=enriched,
        unmatched_payments_df=join_res["unmatched_payments_df"],
        orders_missing_payment_df=join_res["orders_missing_payment_df"],
        output_dir=out_dir,
    )

    assert summary["kpis"]["total_orders"] == 2
    assert summary["kpis"]["total_net_sales"] == 1250.0
    assert summary["unmatched_payment_counts"]["orders_missing_payment"] == 1
    assert summary["unmatched_payment_counts"]["orphan_payments_no_order"] == 1
    assert len(summary["report_files"]) == 10
    assert (out_dir / "executive_summary.json").exists()
