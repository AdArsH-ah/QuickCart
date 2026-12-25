"""Stage 12: Repeatable end-to-end QuickCart PySpark pipeline orchestrator (Mission 9).

Supports:
- Full batch run (Batch 1)
- Idempotent rerun (dynamic partition overwrite prevents duplicate outputs)
- Incremental Batch 2 execution with WatermarkManager + SCD Type 2 customer merge
- Optional data generation, performance benchmarks, troubleshooting suite, and Pandas check
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict

from pyspark.sql import functions as F

from src.analytics.pandas_compare import validate_and_compare_with_pandas
from src.analytics.reports import generate_business_reports
from src.ingestion.data_generator import generate_all_datasets
from src.ingestion.ingest import ingest_all_tables
from src.ingestion.spark_session import create_spark_session
from src.integration.joins import integrate_order_datasets
from src.integration.scd2 import apply_scd2_merge, initialize_scd2_customers
from src.performance.benchmarks import run_performance_benchmarks
from src.performance.troubleshooting import run_troubleshooting_suite
from src.pipeline.reconciliation import build_reconciliation_report
from src.quality.advanced_rules import flag_advanced_anomalies
from src.quality.cleanser import cleanse_all_tables
from src.quality.quality_report import build_quality_summary
from src.storage.parquet_writer import save_all_pipeline_outputs
from src.storage.watermark import WatermarkManager
from src.transformations.metrics import enrich_order_metrics
from src.utils.logger import get_logger, load_config, resolve_path

logger = get_logger("quickcart.pipeline")


def run_pipeline(
    batch_id: str = "batch1",
    raw_dir: str | Path | None = None,
    config_path: str | Path | None = None,
    full_refresh: bool = False,
    incremental: bool = False,
    run_benchmarks: bool = False,
    run_troubleshooting: bool = False,
    validate_pandas: bool = False,
    batch_effective_date: str | None = None,
) -> Dict[str, Any]:
    """Execute the full 12-stage QuickCart PySpark data pipeline."""
    t_start = time.perf_counter()
    cfg = load_config(config_path)

    in_dir = Path(raw_dir) if raw_dir else resolve_path(
        cfg["paths"]["raw_batch2_dir"] if batch_id == "batch2" else cfg["paths"]["raw_dir"]
    )
    clean_dir = resolve_path(cfg["paths"]["clean_dir"])
    rejected_dir = resolve_path(cfg["paths"]["rejected_dir"])
    curated_dir = resolve_path(cfg["paths"]["curated_dir"])
    checkpoint_dir = resolve_path(cfg["paths"]["checkpoint_dir"])
    reports_dir = resolve_path(cfg["paths"]["reports_dir"])
    explain_dir = resolve_path(cfg["paths"]["explain_dir"])
    benchmarks_dir = resolve_path(cfg["paths"]["benchmarks_dir"])

    eff_date = batch_effective_date or (
        cfg["data_generation"]["batch2_start_date"]
        if batch_id == "batch2"
        else cfg["data_generation"]["batch1_start_date"]
    )

    wm_mgr = WatermarkManager(checkpoint_dir)
    if full_refresh:
        wm_mgr.reset()

    spark = create_spark_session()
    try:
        logger.info("=== QUICKCART PIPELINE START | batch=%s | raw_dir=%s | incremental=%s ===", batch_id, in_dir, incremental)

        # Stages 2 & 3: Distributed Ingestion & Schema Profiling
        profile_path = reports_dir / f"ingestion_profile_{batch_id}.json"
        raw_dfs, profiles = ingest_all_tables(spark, in_dir, save_profile_path=profile_path)

        # Stage 4: Data Quality & Cleansing (Mission 2)
        clean_dfs, rejected_dfs = cleanse_all_tables(raw_dfs, cfg)

        # Optional Incremental Watermark filter (Extension 2)
        prev_wm = None
        if incremental and not full_refresh:
            clean_dfs["orders"], prev_wm = wm_mgr.filter_incremental_orders(clean_dfs["orders"], "order_date", strict=True)

        # DQ Report (#11)
        dq_report = build_quality_summary(spark, raw_dfs, clean_dfs, rejected_dfs, output_dir=reports_dir)

        batch_order_cnt = clean_dfs["orders"].count()
        if batch_order_cnt == 0:
            logger.info("No new orders beyond watermark %s. Pipeline exit cleanly (idempotent).", prev_wm)
            return {
                "batch_id": batch_id,
                "status": "NO_NEW_DATA",
                "previous_watermark": prev_wm,
                "batch_orders_processed": 0,
                "elapsed_seconds": round(time.perf_counter() - t_start, 2),
            }

        # Stage 5: Multi-Table Integration (Mission 3)
        join_res = integrate_order_datasets(clean_dfs)
        integrated_df = join_res["integrated_df"]

        # Extension 1: SCD Type 2 Customer Dimension
        scd2_path = curated_dir / "dim_customers_scd2"
        if scd2_path.exists() and not full_refresh and batch_id != "batch1":
            # Eagerly snapshot existing dimension so overwriting the same Parquet path never hits lazy FileNotFoundException
            existing_dim = spark.read.parquet(str(scd2_path)).localCheckpoint(eager=True)
            scd2_customers, scd2_stats = apply_scd2_merge(existing_dim, clean_dfs["customers"], eff_date)
            scd2_customers = scd2_customers.localCheckpoint(eager=True)
        else:
            scd2_customers = initialize_scd2_customers(clean_dfs["customers"], eff_date)
            scd2_stats = {"mode": "initial_load", "rows": scd2_customers.count()}

        # Stage 6: Advanced Transformations (Mission 4)
        enriched_df = enrich_order_metrics(integrated_df)

        # Extension 6: Advanced Data Quality Anomaly Flags
        enriched_df, adv_dq_summary = flag_advanced_anomalies(enriched_df, cfg)
        enriched_df.cache()

        # Stage 10: Partitioned Parquet Storage (Mission 6)
        write_mode = "overwrite"  # dynamic partitionOverwriteMode keeps reruns idempotent!
        storage_summary = save_all_pipeline_outputs(
            spark=spark,
            clean_dfs=clean_dfs,
            rejected_dfs=rejected_dfs,
            enriched_orders_df=enriched_df,
            unmatched_payments_df=join_res["unmatched_payments_df"],
            scd2_customers_df=scd2_customers,
            clean_dir=clean_dir,
            rejected_dir=rejected_dir,
            curated_dir=curated_dir,
            partition_col=cfg["storage"]["order_partition_col"],
            coalesce_n=int(cfg["storage"]["target_coalesce_partitions"]),
            mode=write_mode,
            report_path=reports_dir / f"parquet_verification_{batch_id}.json",
        )

        # Stage 8: Business Analytics Reports #1–#10 (using full curated dataset for cumulative accuracy)
        full_curated_df = spark.read.parquet(str(curated_dir / "orders_enriched"))
        analytics_summary = generate_business_reports(
            spark=spark,
            enriched_df=full_curated_df,
            unmatched_payments_df=join_res["unmatched_payments_df"],
            orders_missing_payment_df=join_res["orders_missing_payment_df"],
            output_dir=reports_dir,
        )

        # Stage 11: Reconciliation Report #12 (Mission 8)
        recon_report = build_reconciliation_report(
            spark=spark,
            raw_dfs=raw_dfs,
            clean_dfs=clean_dfs,
            rejected_dfs=rejected_dfs,
            join_metrics=join_res["join_metrics"],
            enriched_orders_df=enriched_df,
            curated_orders_parquet_path=curated_dir / "orders_enriched",
            output_dir=reports_dir,
        )

        # Advance Watermark Checkpoint (Extension 2 & Mission 9)
        max_dt_row = enriched_df.agg(F.max("order_date").alias("max_dt")).first()["max_dt"]
        max_dt_str = max_dt_row.isoformat() if max_dt_row else None
        wm_state = wm_mgr.advance_watermark(
            batch_id=batch_id,
            new_max_date=max_dt_str,
            rows_processed=batch_order_cnt,
            mode="incremental" if incremental else "batch_dynamic_overwrite",
        )

        # Optional Stage 9: Performance Benchmarks & Troubleshooting Suite
        bm_results = None
        if run_benchmarks:
            bm_results = run_performance_benchmarks(
                spark=spark,
                clean_orders=clean_dfs["orders"],
                clean_customers=clean_dfs["customers"],
                clean_products=clean_dfs["products"],
                enriched_orders=enriched_df,
                explain_dir=explain_dir,
                benchmarks_dir=benchmarks_dir,
            )

        ts_results = None
        if run_troubleshooting:
            ts_results = run_troubleshooting_suite(
                spark=spark,
                clean_dfs=clean_dfs,
                enriched_orders=enriched_df,
                output_dir=benchmarks_dir,
            )

        pd_results = None
        if validate_pandas:
            pd_results = validate_and_compare_with_pandas(
                spark=spark,
                curated_orders_parquet=curated_dir / "orders_enriched",
                raw_orders_csv=in_dir / "orders.csv",
                output_path=benchmarks_dir / "pandas_comparison.json",
            )

        enriched_df.unpersist()

        summary = {
            "batch_id": batch_id,
            "status": "SUCCESS",
            "elapsed_seconds": round(time.perf_counter() - t_start, 2),
            "batch_orders_processed": batch_order_cnt,
            "total_curated_orders": full_curated_df.count(),
            "advanced_dq_flags": adv_dq_summary,
            "scd2_stats": scd2_stats,
            "watermark_state": wm_state,
            "reconciled": recon_report["overall_reconciled"],
            "parquet_all_verified": storage_summary["all_verified"],
            "kpis": analytics_summary["kpis"],
            "benchmarks_ran": bm_results is not None,
            "troubleshooting_ran": ts_results is not None,
            "pandas_validation_passed": pd_results["validation_passed"] if pd_results else None,
        }
        with (reports_dir / f"pipeline_run_summary_{batch_id}.json").open("w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2, default=str)

        logger.info(
            "=== PIPELINE COMPLETE | batch=%s | elapsed=%.2fs | batch_orders=%d | total_curated=%d | reconciled=%s ===",
            batch_id, summary["elapsed_seconds"], batch_order_cnt, summary["total_curated_orders"], summary["reconciled"],
        )
        return summary
    finally:
        spark.stop()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="QuickCart – PySpark Data Engineering Pipeline")
    parser.add_argument("--generate-data", action="store_true", help="Generate synthetic Batch 1 & Batch 2 CSV datasets first")
    parser.add_argument("--batch", default="batch1", help="Batch identifier (e.g., batch1, batch2)")
    parser.add_argument("--raw-dir", default=None, help="Override input CSV directory")
    parser.add_argument("--config", default=None, help="Override pipeline_config.yaml path")
    parser.add_argument("--full-refresh", action="store_true", help="Reset watermark checkpoint before running")
    parser.add_argument("--incremental", action="store_true", help="Filter orders strictly after persisted watermark")
    parser.add_argument("--run-benchmarks", action="store_true", help="Run Mission 7 performance benchmarks & explain plans")
    parser.add_argument("--run-troubleshooting", action="store_true", help="Run T01/T02/T03/T05/T08 reproduction suite")
    parser.add_argument("--validate-pandas", action="store_true", help="Run independent Pandas validation & memory check")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.generate_data:
        generate_all_datasets(config_path=args.config)
    run_pipeline(
        batch_id=args.batch,
        raw_dir=args.raw_dir,
        config_path=args.config,
        full_refresh=args.full_refresh,
        incremental=args.incremental,
        run_benchmarks=args.run_benchmarks,
        run_troubleshooting=args.run_troubleshooting,
        validate_pandas=args.validate_pandas,
    )
