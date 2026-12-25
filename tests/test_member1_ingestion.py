"""Unit tests for Member 1: Data Generation, Schemas, and Ingestion."""

from __future__ import annotations

from pathlib import Path

from src.ingestion.ingest import ingest_all_tables, read_csv_with_schema
from src.ingestion.schemas import CORRUPT_COL, RAW_SCHEMAS
from src.utils.logger import PROJECT_ROOT


def test_raw_csv_files_exist():
    raw_dir = PROJECT_ROOT / "data" / "raw"
    for fname in ["orders.csv", "customers.csv", "products.csv", "payments.csv", "deliveries.csv"]:
        fpath = raw_dir / fname
        assert fpath.exists(), f"Missing {fpath}"
        assert fpath.stat().st_size > 1000


def test_orders_has_at_least_100k_rows(spark):
    df = read_csv_with_schema(spark, PROJECT_ROOT / "data" / "raw" / "orders.csv", "orders")
    assert df.count() >= 100_000


def test_explicit_schemas_include_corrupt_record():
    for name, schema in RAW_SCHEMAS.items():
        field_names = [f.name for f in schema.fields]
        assert CORRUPT_COL in field_names, f"{name} schema missing {CORRUPT_COL}"


def test_ingest_sample_tables_profiles(spark):
    sample_dir = PROJECT_ROOT / "data" / "sample"
    dfs, profiles = ingest_all_tables(spark, sample_dir)
    assert set(dfs.keys()) == {"orders", "customers", "products", "payments", "deliveries"}
    for name, prof in profiles.items():
        assert prof["row_count"] > 0
        assert "null_counts" in prof
