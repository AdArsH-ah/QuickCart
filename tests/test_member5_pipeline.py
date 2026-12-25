"""Unit tests for Member 5: Storage, Watermark, Salted Skew Mitigation, and Idempotency."""

from __future__ import annotations

from datetime import date

from src.performance.optimizations import salted_city_aggregation
from src.storage.parquet_writer import verify_parquet_dataset, write_parquet_dataset
from src.storage.watermark import WatermarkManager


def test_dynamic_partition_overwrite_is_idempotent(spark, tmp_path):
    df = spark.createDataFrame(
        [
            ("ORD1", date(2025, 1, 5), "2025-01", "Mumbai", 2, 100.0),
            ("ORD2", date(2025, 1, 6), "2025-01", "Delhi", 1, 200.0),
        ],
        ["order_id", "order_date", "order_month", "city", "quantity", "net_sales"],
    )
    out = tmp_path / "orders_pq"
    write_parquet_dataset(df, out, partition_cols=["order_month"], mode="overwrite", coalesce_n=2)
    write_parquet_dataset(df, out, partition_cols=["order_month"], mode="overwrite", coalesce_n=2)
    ver = verify_parquet_dataset(spark, out, expected_count=2, dataset_name="test_idem")
    assert ver["count_match"] is True
    assert ver["partitions"] == ["order_month=2025-01"]


def test_watermark_filters_incremental_records(spark, tmp_path):
    wm = WatermarkManager(tmp_path / "ckpt")
    wm.advance_watermark("batch1", "2025-09-30", rows_processed=100)

    df = spark.createDataFrame(
        [("O1", date(2025, 9, 29)), ("O2", date(2025, 9, 30)), ("O3", date(2025, 10, 1))],
        ["order_id", "order_date"],
    )
    filtered, prev = wm.filter_incremental_orders(df, "order_date", strict=True)
    assert prev == "2025-09-30"
    assert [r["order_id"] for r in filtered.collect()] == ["O3"]


def test_salted_aggregation_matches_direct(spark):
    rows = [("Mumbai", 10.0, 1)] * 50 + [("Surat", 20.0, 2)] * 5
    df = spark.createDataFrame(rows, ["city", "net_sales", "quantity"])
    salted = {r["city"]: float(r["total_net_sales"]) for r in salted_city_aggregation(df, "city", 4).collect()}
    assert salted["Mumbai"] == 500.0
    assert salted["Surat"] == 100.0
