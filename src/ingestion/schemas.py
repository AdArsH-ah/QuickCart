"""Explicit StructType schemas for QuickCart raw and curated datasets (Mission 1).

Why explicit schemas matter in production PySpark:
1. Performance: Avoids an extra full-file pass required by inferSchema=True.
2. Predictability & Safety: Prevents silent type drift (e.g., postal codes or IDs
   inferred as integers, or numeric columns coerced to string when one bad row arrives).
3. Corrupt Record Capture: Using StringType for raw ingestion with PERMISSIVE mode
   preserves malformed dates and non-numeric strings so Stage 4 (Data Quality) can
   route them to rejected tables with exact rejection reasons instead of silently
   turning them into NULLs during CSV parsing.
4. Schema Contract Enforcement: Acts as an explicit contract between upstream
   producers (Member 1) and downstream consumers (Members 2, 3, and 4).
"""

from __future__ import annotations

from pyspark.sql.types import (
    DateType,
    DoubleType,
    IntegerType,
    StringType,
    StructField,
    StructType,
)

CORRUPT_COL = "_corrupt_record"

# Raw ingestion schemas: all business fields read as StringType so malformed values
# (e.g., "not-a-date", "abc") are retained for auditable Data Quality validation.
ORDERS_RAW_SCHEMA = StructType([
    StructField("order_id", StringType(), True),
    StructField("order_date", StringType(), True),
    StructField("customer_id", StringType(), True),
    StructField("product_id", StringType(), True),
    StructField("quantity", StringType(), True),
    StructField("unit_price", StringType(), True),
    StructField("discount", StringType(), True),
    StructField("channel", StringType(), True),
    StructField("city", StringType(), True),
    StructField(CORRUPT_COL, StringType(), True),
])

CUSTOMERS_RAW_SCHEMA = StructType([
    StructField("customer_id", StringType(), True),
    StructField("customer_name", StringType(), True),
    StructField("email", StringType(), True),
    StructField("city", StringType(), True),
    StructField("customer_segment", StringType(), True),
    StructField("registration_date", StringType(), True),
    StructField(CORRUPT_COL, StringType(), True),
])

PRODUCTS_RAW_SCHEMA = StructType([
    StructField("product_id", StringType(), True),
    StructField("product_name", StringType(), True),
    StructField("category", StringType(), True),
    StructField("brand", StringType(), True),
    StructField("list_price", StringType(), True),
    StructField("active_flag", StringType(), True),
    StructField(CORRUPT_COL, StringType(), True),
])

PAYMENTS_RAW_SCHEMA = StructType([
    StructField("payment_id", StringType(), True),
    StructField("order_id", StringType(), True),
    StructField("payment_date", StringType(), True),
    StructField("payment_method", StringType(), True),
    StructField("payment_amount", StringType(), True),
    StructField("payment_status", StringType(), True),
    StructField(CORRUPT_COL, StringType(), True),
])

DELIVERIES_RAW_SCHEMA = StructType([
    StructField("delivery_id", StringType(), True),
    StructField("order_id", StringType(), True),
    StructField("dispatch_date", StringType(), True),
    StructField("delivery_date", StringType(), True),
    StructField("delivery_status", StringType(), True),
    StructField("courier_partner", StringType(), True),
    StructField(CORRUPT_COL, StringType(), True),
])

# Typed curated schemas (applied strictly after Stage 4 cleansing / validation)
ORDERS_TYPED_SCHEMA = StructType([
    StructField("order_id", StringType(), False),
    StructField("order_date", DateType(), False),
    StructField("customer_id", StringType(), False),
    StructField("product_id", StringType(), False),
    StructField("quantity", IntegerType(), False),
    StructField("unit_price", DoubleType(), False),
    StructField("discount", DoubleType(), False),
    StructField("channel", StringType(), False),
    StructField("city", StringType(), False),
])

CUSTOMERS_TYPED_SCHEMA = StructType([
    StructField("customer_id", StringType(), False),
    StructField("customer_name", StringType(), True),
    StructField("email", StringType(), True),
    StructField("city", StringType(), True),
    StructField("customer_segment", StringType(), True),
    StructField("registration_date", DateType(), True),
])

PRODUCTS_TYPED_SCHEMA = StructType([
    StructField("product_id", StringType(), False),
    StructField("product_name", StringType(), True),
    StructField("category", StringType(), False),
    StructField("brand", StringType(), True),
    StructField("list_price", DoubleType(), False),
    StructField("active_flag", StringType(), True),
])

PAYMENTS_TYPED_SCHEMA = StructType([
    StructField("payment_id", StringType(), False),
    StructField("order_id", StringType(), False),
    StructField("payment_date", DateType(), True),
    StructField("payment_method", StringType(), True),
    StructField("payment_amount", DoubleType(), False),
    StructField("payment_status", StringType(), False),
])

DELIVERIES_TYPED_SCHEMA = StructType([
    StructField("delivery_id", StringType(), False),
    StructField("order_id", StringType(), False),
    StructField("dispatch_date", DateType(), True),
    StructField("delivery_date", DateType(), True),
    StructField("delivery_status", StringType(), False),
    StructField("courier_partner", StringType(), True),
])

RAW_SCHEMAS = {
    "orders": ORDERS_RAW_SCHEMA,
    "customers": CUSTOMERS_RAW_SCHEMA,
    "products": PRODUCTS_RAW_SCHEMA,
    "payments": PAYMENTS_RAW_SCHEMA,
    "deliveries": DELIVERIES_RAW_SCHEMA,
}

TYPED_SCHEMAS = {
    "orders": ORDERS_TYPED_SCHEMA,
    "customers": CUSTOMERS_TYPED_SCHEMA,
    "products": PRODUCTS_TYPED_SCHEMA,
    "payments": PAYMENTS_TYPED_SCHEMA,
    "deliveries": DELIVERIES_TYPED_SCHEMA,
}

SCHEMA_IMPORTANCE_NOTES = """
Why Explicit Schemas Matter in QuickCart:
- Eliminates Spark's extra scan pass required by inferSchema=True.
- Guarantees column names and types stay stable across batch 1, batch 2, and reruns.
- Captures corrupt rows via _corrupt_record instead of failing the whole distributed job.
- Preserves raw malformed values (dates/numbers) as strings during ingestion so the
  Data Quality stage can quarantine and explain every single invalid record.
""".strip()
