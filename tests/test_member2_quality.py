"""Unit tests for Member 2: Data Quality & Cleansing."""

from __future__ import annotations

from src.ingestion.schemas import (
    CUSTOMERS_RAW_SCHEMA,
    ORDERS_RAW_SCHEMA,
    PRODUCTS_RAW_SCHEMA,
)
from src.quality.cleanser import cleanse_customers, cleanse_orders, cleanse_products
from src.utils.logger import load_config


def test_cleanser_routes_invalid_orders_and_preserves_duplicates(spark):
    cfg = load_config()
    cust_rows = [
        ("CUST000001", "Aarav Sharma", "a@example.com", "Mumbai", "VIP", "2024-01-10", None),
    ]
    prod_rows = [
        ("PROD00001", "Phone X", "Electronics", "NovaTech", "1000.0", "Y", None),
    ]
    order_rows = [
        # Valid row
        ("ORD001", "2025-01-15", "CUST000001", "PROD00001", "2", "1000.0", "100.0", "Web", "Mumbai", None),
        # Exact duplicate of ORD001
        ("ORD001", "2025-01-15", "CUST000001", "PROD00001", "2", "1000.0", "100.0", "Web", "Mumbai", None),
        # Key-conflict duplicate of ORD001 (different quantity!)
        ("ORD001", "2025-01-15", "CUST000001", "PROD00001", "3", "1000.0", "100.0", "Web", "Mumbai", None),
        # Bad date + negative price + bad qty
        ("ORD002", "2025/13/45", "CUST000001", "PROD00001", "-1", "-50.0", "0.0", "Web", "Mumbai", None),
        # Orphan customer ID
        ("ORD003", "2025-01-16", "CUST999999", "PROD00001", "1", "1000.0", "0.0", "Mobile App", "Pune", None),
        # Invalid discount (> gross)
        ("ORD004", "2025-01-17", "CUST000001", "PROD00001", "1", "100.0", "150.0", "Web", "Delhi", None),
    ]

    c_df, _ = cleanse_customers(spark.createDataFrame(cust_rows, CUSTOMERS_RAW_SCHEMA), cfg)
    p_df, _ = cleanse_products(spark.createDataFrame(prod_rows, PRODUCTS_RAW_SCHEMA), cfg)
    clean_o, rej_o = cleanse_orders(spark.createDataFrame(order_rows, ORDERS_RAW_SCHEMA), c_df, p_df, cfg)

    # Balance invariant: clean + rejected == source
    assert clean_o.count() + rej_o.count() == len(order_rows)
    assert clean_o.count() == 1
    assert rej_o.count() == 5

    reasons = {r["order_id"] + ":" + r["rejection_reason"] for r in rej_o.select("order_id", "rejection_reason").collect()}
    assert any("DUPLICATE_EXACT_RECORD" in x for x in reasons)
    assert any("DUPLICATE_KEY_CONFLICT" in x for x in reasons)
    assert any("MALFORMED_ORDER_DATE" in x and "INVALID_UNIT_PRICE" in x and "INVALID_QUANTITY" in x for x in reasons)
    assert any("ORPHAN_CUSTOMER_ID" in x for x in reasons)
    assert any("INVALID_DISCOUNT" in x for x in reasons)
