"""Unit tests for Member 3: Multi-Table Integration, SCD2, Metrics, and Window Functions."""

from __future__ import annotations

from datetime import date

from src.integration.joins import integrate_order_datasets
from src.integration.scd2 import apply_scd2_merge, initialize_scd2_customers
from src.transformations.metrics import enrich_order_metrics
from src.transformations.windows import (
    latest_order_per_customer,
    running_daily_revenue,
    top_customers_by_city,
    top_products_by_category,
)


def test_integration_prevents_row_multiplication(spark):
    orders = spark.createDataFrame(
        [
            ("ORD1", date(2025, 1, 1), "C1", "P1", 2, 100.0, 20.0, "Web", "Mumbai", "NONE"),
            ("ORD2", date(2025, 1, 2), "C1", "P1", 1, 100.0, 0.0, "Mobile App", "Mumbai", "NONE"),
        ],
        ["order_id", "order_date", "customer_id", "product_id", "quantity", "unit_price", "discount", "channel", "city", "quality_issue"],
    )
    customers = spark.createDataFrame(
        [("C1", "Aarav", "a@x.com", "Mumbai", "VIP", date(2024, 1, 1), "NONE")],
        ["customer_id", "customer_name", "email", "city", "customer_segment", "registration_date", "quality_issue"],
    )
    products = spark.createDataFrame(
        [("P1", "Widget", "Electronics", "NovaTech", 100.0, "Y", "NONE")],
        ["product_id", "product_name", "category", "brand", "list_price", "active_flag", "quality_issue"],
    )
    payments = spark.createDataFrame(
        [
            ("PAY1", "ORD1", date(2025, 1, 1), "UPI", 100.0, "SUCCESS", "NONE"),
            ("PAY2", "ORD1", date(2025, 1, 1), "UPI", 80.0, "SUCCESS", "NONE"),
            ("PAY3", "ORD_GHOST", date(2025, 1, 2), "COD", 50.0, "FAILED", "NONE"),
        ],
        ["payment_id", "order_id", "payment_date", "payment_method", "payment_amount", "payment_status", "quality_issue"],
    )
    deliveries = spark.createDataFrame(
        [
            ("DEL1", "ORD1", date(2025, 1, 1), date(2025, 1, 3), "DELAYED", "SwiftShip", "NONE"),
            ("DEL2", "ORD1", date(2025, 1, 2), date(2025, 1, 5), "DELIVERED", "QuickExpress", "NONE"),
        ],
        ["delivery_id", "order_id", "dispatch_date", "delivery_date", "delivery_status", "courier_partner", "quality_issue"],
    )

    res = integrate_order_datasets(
        {"orders": orders, "customers": customers, "products": products, "payments": payments, "deliveries": deliveries}
    )
    assert res["join_metrics"]["row_multiplication_prevented"] is True
    assert res["integrated_df"].count() == 2
    assert res["unmatched_payments_df"].count() == 1
    assert res["orders_missing_payment_df"].count() == 1

    enriched = enrich_order_metrics(res["integrated_df"])
    ord1 = enriched.filter("order_id = 'ORD1'").first().asDict()
    assert ord1["gross_amount"] == 200.0
    assert ord1["net_sales"] == 180.0
    assert ord1["is_repeat_customer"] is True
    assert ord1["total_paid_amount"] == 180.0
    assert ord1["delivery_days"] == 3

    assert running_daily_revenue(enriched).count() == 2
    assert top_products_by_category(enriched, 10).count() == 1
    assert top_customers_by_city(enriched, 10).count() == 1
    assert latest_order_per_customer(enriched).first()["latest_order_id"] == "ORD2"


def test_scd2_tracks_city_change_and_new_customer(spark):
    b1 = spark.createDataFrame(
        [
            ("C1", "Aarav", "a@x.com", "Mumbai", "Consumer", date(2024, 1, 1)),
            ("C2", "Priya", "p@x.com", "Pune", "SMB", date(2024, 2, 1)),
        ],
        ["customer_id", "customer_name", "email", "city", "customer_segment", "registration_date"],
    )
    b2 = spark.createDataFrame(
        [
            ("C1", "Aarav", "a@x.com", "Bengaluru", "VIP", date(2024, 1, 1)),
            ("C2", "Priya", "p@x.com", "Pune", "SMB", date(2024, 2, 1)),
            ("C3", "Rohan", "r@x.com", "Delhi", "Consumer", date(2025, 10, 1)),
        ],
        ["customer_id", "customer_name", "email", "city", "customer_segment", "registration_date"],
    )
    dim1 = initialize_scd2_customers(b1, "2025-01-01")
    dim2, stats = apply_scd2_merge(dim1, b2, "2025-10-01")

    assert stats["changed_customers_updated"] == 1
    assert stats["new_customers_inserted"] == 1
    assert dim2.count() == 4
    c1_rows = dim2.filter("customer_id = 'C1'").orderBy("version").collect()
    assert len(c1_rows) == 2
    assert c1_rows[0]["is_current"] is False and c1_rows[0]["city"] == "Mumbai"
    assert c1_rows[1]["is_current"] is True and c1_rows[1]["city"] == "Bengaluru"
