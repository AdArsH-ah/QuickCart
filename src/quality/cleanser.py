"""Stage 4: Data quality cleansing pipelines for all 5 QuickCart tables (Mission 2).

Every cleanser splits its raw DataFrame into:
  - clean_df: typed columns + quality_issue column ('NONE' or soft warning)
  - rejected_df: original fields + rejection_reason + quality_issue + source_table
Never blindly drops duplicate records; exact duplicates and conflicting business-key
duplicates are preserved in rejected_df for full auditability.
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from src.ingestion.schemas import CORRUPT_COL
from src.quality.validators import (
    combine_reasons,
    is_blank,
    safe_to_date,
    safe_to_double,
    safe_to_int,
    tag_duplicates,
)
from src.utils.logger import get_logger, load_config

logger = get_logger("quickcart.cleanser")


def _drop_corrupt_col(df: DataFrame) -> DataFrame:
    return df.drop(CORRUPT_COL) if CORRUPT_COL in df.columns else df


def cleanse_customers(raw_df: DataFrame, cfg: Dict[str, Any]) -> Tuple[DataFrame, DataFrame]:
    """Validate and cleanse customers master data."""
    valid_segments = cfg["quality"]["valid_segments"]
    payload_cols = ["customer_id", "customer_name", "email", "city", "customer_segment", "registration_date"]

    df = tag_duplicates(raw_df, ["customer_id"], payload_cols, ["registration_date", "email"])
    df = df.withColumn("__reg_date_parsed", safe_to_date("registration_date"))

    corrupt_cond = F.col(CORRUPT_COL).isNotNull() if CORRUPT_COL in df.columns else F.lit(False)
    reason = combine_reasons([
        (corrupt_cond, "MALFORMED_CSV_ROW"),
        (is_blank("customer_id"), "MISSING_CUSTOMER_ID"),
        (F.col("__dup_type") == "EXACT_DUPLICATE", "DUPLICATE_EXACT_RECORD"),
        (F.col("__dup_type") == "KEY_CONFLICT_DUPLICATE", "DUPLICATE_KEY_CONFLICT"),
        (~is_blank("registration_date") & F.col("__reg_date_parsed").isNull(), "MALFORMED_REGISTRATION_DATE"),
    ])

    soft_issue = combine_reasons([
        (is_blank("email"), "NULL_EMAIL"),
        (is_blank("city"), "NULL_CITY_IMPUTED"),
        (~F.col("customer_segment").isin(valid_segments), "UNEXPECTED_SEGMENT"),
        (F.col("__key_occurrence_count") > 1, "HAS_DUPLICATE_KEY_VARIANT"),
    ])

    tagged = df.withColumn("rejection_reason", reason).withColumn(
        "quality_issue", F.coalesce(F.nullif(soft_issue, F.lit("")), F.lit("NONE"))
    )

    rejected = (
        _drop_corrupt_col(tagged.filter(F.col("rejection_reason") != ""))
        .drop("__reg_date_parsed", "__dup_type", "__key_occurrence_count")
        .withColumn("source_table", F.lit("customers"))
    )

    clean = (
        _drop_corrupt_col(tagged.filter(F.col("rejection_reason") == ""))
        .select(
            F.trim("customer_id").alias("customer_id"),
            F.coalesce(F.nullif(F.trim("customer_name"), F.lit("")), F.lit("Unknown Customer")).alias("customer_name"),
            F.nullif(F.trim("email"), F.lit("")).alias("email"),
            F.coalesce(F.nullif(F.trim("city"), F.lit("")), F.lit("Unknown")).alias("city"),
            F.when(F.col("customer_segment").isin(valid_segments), F.trim("customer_segment"))
            .otherwise(F.lit("Consumer"))
            .alias("customer_segment"),
            F.col("__reg_date_parsed").alias("registration_date"),
            F.col("quality_issue"),
        )
    )
    return clean, rejected


def cleanse_products(raw_df: DataFrame, cfg: Dict[str, Any]) -> Tuple[DataFrame, DataFrame]:
    """Validate and cleanse product catalog data."""
    valid_categories = cfg["quality"]["valid_categories"]
    payload_cols = ["product_id", "product_name", "category", "brand", "list_price", "active_flag"]

    df = tag_duplicates(raw_df, ["product_id"], payload_cols, ["product_name", "list_price"])
    df = df.withColumn("__list_price_num", safe_to_double("list_price"))

    corrupt_cond = F.col(CORRUPT_COL).isNotNull() if CORRUPT_COL in df.columns else F.lit(False)
    reason = combine_reasons([
        (corrupt_cond, "MALFORMED_CSV_ROW"),
        (is_blank("product_id"), "MISSING_PRODUCT_ID"),
        (F.col("__dup_type") == "EXACT_DUPLICATE", "DUPLICATE_EXACT_RECORD"),
        (F.col("__dup_type") == "KEY_CONFLICT_DUPLICATE", "DUPLICATE_KEY_CONFLICT"),
        (F.col("__list_price_num").isNull() | (F.col("__list_price_num") <= 0), "INVALID_LIST_PRICE"),
        (~F.trim("category").isin(valid_categories), "UNEXPECTED_CATEGORY"),
    ])

    soft_issue = combine_reasons([
        (F.col("__key_occurrence_count") > 1, "HAS_DUPLICATE_KEY_VARIANT"),
    ])

    tagged = df.withColumn("rejection_reason", reason).withColumn(
        "quality_issue", F.coalesce(F.nullif(soft_issue, F.lit("")), F.lit("NONE"))
    )

    rejected = (
        _drop_corrupt_col(tagged.filter(F.col("rejection_reason") != ""))
        .drop("__list_price_num", "__dup_type", "__key_occurrence_count")
        .withColumn("source_table", F.lit("products"))
    )

    clean = (
        _drop_corrupt_col(tagged.filter(F.col("rejection_reason") == ""))
        .select(
            F.trim("product_id").alias("product_id"),
            F.trim("product_name").alias("product_name"),
            F.trim("category").alias("category"),
            F.trim("brand").alias("brand"),
            F.round(F.col("__list_price_num"), 2).alias("list_price"),
            F.coalesce(F.nullif(F.trim("active_flag"), F.lit("")), F.lit("Y")).alias("active_flag"),
            F.col("quality_issue"),
        )
    )
    return clean, rejected


def cleanse_orders(
    raw_df: DataFrame,
    clean_customers_df: DataFrame,
    clean_products_df: DataFrame,
    cfg: Dict[str, Any],
) -> Tuple[DataFrame, DataFrame]:
    """Validate and cleanse orders including duplicate detection and FK checks."""
    valid_channels = cfg["quality"]["valid_channels"]
    max_disc_ratio = float(cfg["quality"]["max_discount_ratio"])
    payload_cols = [
        "order_id", "order_date", "customer_id", "product_id",
        "quantity", "unit_price", "discount", "channel", "city",
    ]

    df = tag_duplicates(raw_df, ["order_id"], payload_cols, ["order_date", "quantity"])
    df = (
        df.withColumn("__order_date_parsed", safe_to_date("order_date"))
        .withColumn("__qty_num", safe_to_int("quantity"))
        .withColumn("__unit_price_num", safe_to_double("unit_price"))
        .withColumn("__discount_num", safe_to_double("discount"))
    )
    df = df.withColumn("__gross_calc", F.col("__qty_num") * F.col("__unit_price_num"))

    # Referential integrity flags via lightweight broadcast left joins on valid IDs
    valid_cids = F.broadcast(clean_customers_df.select(F.col("customer_id").alias("__valid_cid")).dropDuplicates())
    valid_pids = F.broadcast(clean_products_df.select(F.col("product_id").alias("__valid_pid")).dropDuplicates())
    df = df.join(valid_cids, F.trim(df["customer_id"]) == valid_cids["__valid_cid"], "left")
    df = df.join(valid_pids, F.trim(df["product_id"]) == valid_pids["__valid_pid"], "left")

    corrupt_cond = F.col(CORRUPT_COL).isNotNull() if CORRUPT_COL in df.columns else F.lit(False)
    reason = combine_reasons([
        (corrupt_cond, "MALFORMED_CSV_ROW"),
        (is_blank("order_id"), "MISSING_ORDER_ID"),
        (F.col("__dup_type") == "EXACT_DUPLICATE", "DUPLICATE_EXACT_RECORD"),
        (F.col("__dup_type") == "KEY_CONFLICT_DUPLICATE", "DUPLICATE_KEY_CONFLICT"),
        (is_blank("customer_id"), "MISSING_CUSTOMER_ID"),
        (~is_blank("customer_id") & F.col("__valid_cid").isNull(), "ORPHAN_CUSTOMER_ID"),
        (is_blank("product_id"), "MISSING_PRODUCT_ID"),
        (~is_blank("product_id") & F.col("__valid_pid").isNull(), "ORPHAN_PRODUCT_ID"),
        (F.col("__order_date_parsed").isNull(), "MALFORMED_ORDER_DATE"),
        (F.col("__qty_num").isNull() | (F.col("__qty_num") <= 0) | (F.col("__qty_num") > 100), "INVALID_QUANTITY"),
        (F.col("__unit_price_num").isNull() | (F.col("__unit_price_num") <= 0), "INVALID_UNIT_PRICE"),
        (
            F.col("__discount_num").isNull()
            | (F.col("__discount_num") < 0)
            | (
                F.col("__gross_calc").isNotNull()
                & (F.col("__gross_calc") > 0)
                & (F.col("__discount_num") > F.col("__gross_calc") * max_disc_ratio)
            ),
            "INVALID_DISCOUNT",
        ),
        (~F.trim("channel").isin(valid_channels), "UNEXPECTED_CHANNEL"),
    ])

    soft_issue = combine_reasons([
        (is_blank("city"), "NULL_CITY_IMPUTED"),
        (F.col("__key_occurrence_count") > 1, "HAS_DUPLICATE_KEY_VARIANT"),
    ])

    tagged = df.withColumn("rejection_reason", reason).withColumn(
        "quality_issue", F.coalesce(F.nullif(soft_issue, F.lit("")), F.lit("NONE"))
    )

    helper_cols = [
        "__order_date_parsed", "__qty_num", "__unit_price_num", "__discount_num",
        "__gross_calc", "__valid_cid", "__valid_pid", "__dup_type", "__key_occurrence_count",
    ]
    rejected = (
        _drop_corrupt_col(tagged.filter(F.col("rejection_reason") != ""))
        .drop(*helper_cols)
        .withColumn("source_table", F.lit("orders"))
    )

    clean = (
        _drop_corrupt_col(tagged.filter(F.col("rejection_reason") == ""))
        .select(
            F.trim("order_id").alias("order_id"),
            F.col("__order_date_parsed").alias("order_date"),
            F.trim("customer_id").alias("customer_id"),
            F.trim("product_id").alias("product_id"),
            F.col("__qty_num").alias("quantity"),
            F.round(F.col("__unit_price_num"), 2).alias("unit_price"),
            F.round(F.col("__discount_num"), 2).alias("discount"),
            F.trim("channel").alias("channel"),
            F.coalesce(F.nullif(F.trim("city"), F.lit("")), F.lit("Unknown")).alias("city"),
            F.col("quality_issue"),
        )
    )
    return clean, rejected


def cleanse_payments(raw_df: DataFrame, cfg: Dict[str, Any]) -> Tuple[DataFrame, DataFrame]:
    """Validate and cleanse payment records. Preserves orphan payments for unmatched report."""
    valid_methods = cfg["quality"]["valid_payment_methods"]
    valid_statuses = cfg["quality"]["valid_payment_statuses"]
    payload_cols = ["payment_id", "order_id", "payment_date", "payment_method", "payment_amount", "payment_status"]

    df = tag_duplicates(raw_df, ["payment_id"], payload_cols, ["payment_date", "payment_amount"])
    df = (
        df.withColumn("__pay_date_parsed", safe_to_date("payment_date"))
        .withColumn("__pay_amt_num", safe_to_double("payment_amount"))
    )

    corrupt_cond = F.col(CORRUPT_COL).isNotNull() if CORRUPT_COL in df.columns else F.lit(False)
    reason = combine_reasons([
        (corrupt_cond, "MALFORMED_CSV_ROW"),
        (is_blank("payment_id"), "MISSING_PAYMENT_ID"),
        (is_blank("order_id"), "MISSING_ORDER_ID"),
        (F.col("__dup_type") == "EXACT_DUPLICATE", "DUPLICATE_EXACT_RECORD"),
        (F.col("__dup_type") == "KEY_CONFLICT_DUPLICATE", "DUPLICATE_KEY_CONFLICT"),
        (F.col("__pay_amt_num").isNull() | (F.col("__pay_amt_num") <= 0), "INVALID_PAYMENT_AMOUNT"),
        (~is_blank("payment_date") & F.col("__pay_date_parsed").isNull(), "MALFORMED_PAYMENT_DATE"),
        (~F.trim("payment_status").isin(valid_statuses), "UNEXPECTED_PAYMENT_STATUS"),
    ])

    soft_issue = combine_reasons([
        (~F.trim("payment_method").isin(valid_methods), "UNEXPECTED_PAYMENT_METHOD"),
        (F.trim("order_id").startswith("ORD_ORPHAN"), "ORPHAN_PAYMENT_CANDIDATE"),
    ])

    tagged = df.withColumn("rejection_reason", reason).withColumn(
        "quality_issue", F.coalesce(F.nullif(soft_issue, F.lit("")), F.lit("NONE"))
    )

    rejected = (
        _drop_corrupt_col(tagged.filter(F.col("rejection_reason") != ""))
        .drop("__pay_date_parsed", "__pay_amt_num", "__dup_type", "__key_occurrence_count")
        .withColumn("source_table", F.lit("payments"))
    )

    clean = (
        _drop_corrupt_col(tagged.filter(F.col("rejection_reason") == ""))
        .select(
            F.trim("payment_id").alias("payment_id"),
            F.trim("order_id").alias("order_id"),
            F.col("__pay_date_parsed").alias("payment_date"),
            F.coalesce(F.nullif(F.trim("payment_method"), F.lit("")), F.lit("Unknown")).alias("payment_method"),
            F.round(F.col("__pay_amt_num"), 2).alias("payment_amount"),
            F.trim("payment_status").alias("payment_status"),
            F.col("quality_issue"),
        )
    )
    return clean, rejected


def cleanse_deliveries(raw_df: DataFrame, cfg: Dict[str, Any]) -> Tuple[DataFrame, DataFrame]:
    """Validate and cleanse delivery records including dispatch <= delivery date check."""
    valid_statuses = cfg["quality"]["valid_delivery_statuses"]
    payload_cols = ["delivery_id", "order_id", "dispatch_date", "delivery_date", "delivery_status", "courier_partner"]

    df = tag_duplicates(raw_df, ["delivery_id"], payload_cols, ["dispatch_date", "delivery_date"])
    df = (
        df.withColumn("__dispatch_dt", safe_to_date("dispatch_date"))
        .withColumn("__delivery_dt", safe_to_date("delivery_date"))
    )

    corrupt_cond = F.col(CORRUPT_COL).isNotNull() if CORRUPT_COL in df.columns else F.lit(False)
    reason = combine_reasons([
        (corrupt_cond, "MALFORMED_CSV_ROW"),
        (is_blank("delivery_id"), "MISSING_DELIVERY_ID"),
        (is_blank("order_id"), "MISSING_ORDER_ID"),
        (F.col("__dup_type") == "EXACT_DUPLICATE", "DUPLICATE_EXACT_RECORD"),
        (F.col("__dup_type") == "KEY_CONFLICT_DUPLICATE", "DUPLICATE_KEY_CONFLICT"),
        (~is_blank("dispatch_date") & F.col("__dispatch_dt").isNull(), "MALFORMED_DISPATCH_DATE"),
        (~is_blank("delivery_date") & F.col("__delivery_dt").isNull(), "MALFORMED_DELIVERY_DATE"),
        (
            F.col("__dispatch_dt").isNotNull()
            & F.col("__delivery_dt").isNotNull()
            & (F.col("__delivery_dt") < F.col("__dispatch_dt")),
            "DELIVERY_BEFORE_DISPATCH",
        ),
        (~F.trim("delivery_status").isin(valid_statuses), "UNEXPECTED_DELIVERY_STATUS"),
    ])

    soft_issue = combine_reasons([
        (is_blank("courier_partner"), "NULL_COURIER_IMPUTED"),
    ])

    tagged = df.withColumn("rejection_reason", reason).withColumn(
        "quality_issue", F.coalesce(F.nullif(soft_issue, F.lit("")), F.lit("NONE"))
    )

    rejected = (
        _drop_corrupt_col(tagged.filter(F.col("rejection_reason") != ""))
        .drop("__dispatch_dt", "__delivery_dt", "__dup_type", "__key_occurrence_count")
        .withColumn("source_table", F.lit("deliveries"))
    )

    clean = (
        _drop_corrupt_col(tagged.filter(F.col("rejection_reason") == ""))
        .select(
            F.trim("delivery_id").alias("delivery_id"),
            F.trim("order_id").alias("order_id"),
            F.col("__dispatch_dt").alias("dispatch_date"),
            F.col("__delivery_dt").alias("delivery_date"),
            F.trim("delivery_status").alias("delivery_status"),
            F.coalesce(F.nullif(F.trim("courier_partner"), F.lit("")), F.lit("Unknown Courier")).alias("courier_partner"),
            F.col("quality_issue"),
        )
    )
    return clean, rejected


def cleanse_all_tables(
    raw_dfs: Dict[str, DataFrame],
    cfg: Dict[str, Any] | None = None,
) -> Tuple[Dict[str, DataFrame], Dict[str, DataFrame]]:
    """Run Stage 4 cleansing across all 5 datasets and return (clean_dfs, rejected_dfs)."""
    config = cfg or load_config()
    clean_customers, rej_customers = cleanse_customers(raw_dfs["customers"], config)
    clean_products, rej_products = cleanse_products(raw_dfs["products"], config)
    # Cache small dimensions reused by order FK checks and downstream joins
    clean_customers.cache()
    clean_products.cache()

    clean_orders, rej_orders = cleanse_orders(raw_dfs["orders"], clean_customers, clean_products, config)
    clean_payments, rej_payments = cleanse_payments(raw_dfs["payments"], config)
    clean_deliveries, rej_deliveries = cleanse_deliveries(raw_dfs["deliveries"], config)

    clean_dfs = {
        "customers": clean_customers,
        "products": clean_products,
        "orders": clean_orders,
        "payments": clean_payments,
        "deliveries": clean_deliveries,
    }
    rejected_dfs = {
        "customers": rej_customers,
        "products": rej_products,
        "orders": rej_orders,
        "payments": rej_payments,
        "deliveries": rej_deliveries,
    }
    logger.info("Data quality cleansing complete across all 5 tables.")
    return clean_dfs, rejected_dfs
