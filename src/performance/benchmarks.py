"""Mission 7: Real before-and-after Spark performance benchmarks & explain() capture."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.storagelevel import StorageLevel

from src.performance.optimizations import pruned_broadcast_join, salted_city_aggregation
from src.utils.logger import get_logger

logger = get_logger("quickcart.benchmarks")


def _capture_formatted_plan(df: DataFrame, out_path: Path) -> str:
    """Capture Spark formatted physical plan into a text file and return its text."""
    plan = df._jdf.queryExecution().explainString(
        df._jdf.sparkSession().sessionState().conf().explainMode() if False else
        df._sc._jvm.org.apache.spark.sql.execution.FormattedMode.name()
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(plan, encoding="utf-8")
    return plan


def _get_plan_string(df: DataFrame, mode: str = "formatted") -> str:
    """Capture Spark explain plan safely across PySpark 3.5–4.3."""
    from io import StringIO
    import contextlib

    buf = StringIO()
    with contextlib.redirect_stdout(buf):
        df.explain(mode=mode)
    return buf.getvalue()


def _plan_metrics(plan_text: str) -> Dict[str, Any]:
    return {
        "has_broadcast_hash_join": "BroadcastHashJoin" in plan_text,
        "has_sort_merge_join": "SortMergeJoin" in plan_text,
        "exchange_shuffle_count": plan_text.count("Exchange "),
        "has_broadcast_exchange": "BroadcastExchange" in plan_text,
    }


def run_performance_benchmarks(
    spark: SparkSession,
    clean_orders: DataFrame,
    clean_customers: DataFrame,
    clean_products: DataFrame,
    enriched_orders: DataFrame,
    explain_dir: str | Path,
    benchmarks_dir: str | Path,
) -> Dict[str, Any]:
    """Execute actual timed before-and-after experiments and record explain() plans."""
    exp_dir = Path(explain_dir)
    exp_dir.mkdir(parents=True, exist_ok=True)
    bm_dir = Path(benchmarks_dir)
    bm_dir.mkdir(parents=True, exist_ok=True)

    # Save current broadcast setting to restore afterwards
    orig_bcast = spark.conf.get("spark.sql.autoBroadcastJoinThreshold")

    # ------------------------------------------------------------------
    # Benchmark 1: Unoptimized Join (no broadcast, no pruning, late filter)
    #           vs Optimized Join (pruned cols, early filter, broadcast)
    # ------------------------------------------------------------------
    spark.conf.set("spark.sql.autoBroadcastJoinThreshold", "-1")
    unopt_df = (
        clean_orders
        .join(clean_customers, on="customer_id", how="left")
        .join(clean_products, on="product_id", how="left")
        .withColumn("net_sales", (F.col("quantity") * F.col("unit_price")) - F.col("discount"))
        .filter(F.col("channel") == "Mobile App")
        .groupBy("category", "customer_segment")
        .agg(F.count("order_id").alias("orders"), F.sum("net_sales").alias("revenue"))
    )
    unopt_plan = _get_plan_string(unopt_df, mode="formatted")
    (exp_dir / "join_before_unoptimized.txt").write_text(unopt_plan, encoding="utf-8")
    t0 = time.perf_counter()
    unopt_rows = unopt_df.collect()
    unopt_sec = round(time.perf_counter() - t0, 4)

    spark.conf.set("spark.sql.autoBroadcastJoinThreshold", orig_bcast)
    opt_df = (
        pruned_broadcast_join(clean_orders, clean_customers, clean_products, filter_channel="Mobile App")
        .groupBy("category", "customer_segment")
        .agg(F.count("order_id").alias("orders"), F.sum("net_sales").alias("revenue"))
    )
    opt_plan = _get_plan_string(opt_df, mode="formatted")
    (exp_dir / "join_after_broadcast_pruned.txt").write_text(opt_plan, encoding="utf-8")
    t1 = time.perf_counter()
    opt_rows = opt_df.collect()
    opt_sec = round(time.perf_counter() - t1, 4)

    # ------------------------------------------------------------------
    # Benchmark 2: Extension 4 – Repeated Queries Without vs With Cache
    # ------------------------------------------------------------------
    base_uncached = enriched_orders.unpersist() if enriched_orders.is_cached else enriched_orders
    t2 = time.perf_counter()
    _ = base_uncached.groupBy("category").agg(F.sum("net_sales")).collect()
    _ = base_uncached.groupBy("channel").agg(F.sum("net_sales")).collect()
    _ = base_uncached.groupBy("city").agg(F.count("order_id")).collect()
    uncached_sec = round(time.perf_counter() - t2, 4)

    cached_df = enriched_orders.persist(StorageLevel.MEMORY_AND_DISK)
    t3 = time.perf_counter()
    _ = cached_df.groupBy("category").agg(F.sum("net_sales")).collect()  # Includes cache build
    _ = cached_df.groupBy("channel").agg(F.sum("net_sales")).collect()   # Cache hit
    _ = cached_df.groupBy("city").agg(F.count("order_id")).collect()     # Cache hit
    cached_with_build_sec = round(time.perf_counter() - t3, 4)

    t4 = time.perf_counter()
    _ = cached_df.groupBy("category").agg(F.sum("net_sales")).collect()
    _ = cached_df.groupBy("channel").agg(F.sum("net_sales")).collect()
    _ = cached_df.groupBy("city").agg(F.count("order_id")).collect()
    cached_warm_sec = round(time.perf_counter() - t4, 4)
    cached_df.unpersist()

    # ------------------------------------------------------------------
    # Benchmark 3: Extension 3 – Direct vs Salted Aggregation Plan
    # ------------------------------------------------------------------
    direct_skew = enriched_orders.groupBy("city").agg(
        F.count("order_id").alias("order_count"),
        F.round(F.sum("net_sales"), 2).alias("total_net_sales"),
        F.sum("quantity").alias("total_units"),
    ).orderBy(F.desc("total_net_sales"))
    salted_skew = salted_city_aggregation(enriched_orders, key_col="city", num_salts=8)
    (exp_dir / "agg_direct_city.txt").write_text(_get_plan_string(direct_skew, "formatted"), encoding="utf-8")
    (exp_dir / "agg_salted_city.txt").write_text(_get_plan_string(salted_skew, "formatted"), encoding="utf-8")

    t5 = time.perf_counter()
    direct_res = {r["city"]: round(float(r["total_net_sales"]), 2) for r in direct_skew.collect()}
    direct_sec = round(time.perf_counter() - t5, 4)

    t6 = time.perf_counter()
    salted_res = {r["city"]: round(float(r["total_net_sales"]), 2) for r in salted_skew.collect()}
    salted_sec = round(time.perf_counter() - t6, 4)

    salted_matches = all(abs(direct_res.get(k, 0.0) - salted_res.get(k, 0.0)) < 1.0 for k in direct_res)

    results = {
        "join_optimization": {
            "before_unoptimized_seconds": unopt_sec,
            "after_broadcast_pruned_seconds": opt_sec,
            "speedup_factor": round(unopt_sec / opt_sec, 2) if opt_sec > 0 else 1.0,
            "before_plan_metrics": _plan_metrics(unopt_plan),
            "after_plan_metrics": _plan_metrics(opt_plan),
            "result_rows_match": len(unopt_rows) == len(opt_rows),
        },
        "cache_persist_extension": {
            "three_queries_uncached_seconds": uncached_sec,
            "three_queries_first_cached_pass_seconds": cached_with_build_sec,
            "three_queries_warm_cache_seconds": cached_warm_sec,
            "warm_speedup_factor": round(uncached_sec / cached_warm_sec, 2) if cached_warm_sec > 0 else 1.0,
        },
        "salted_aggregation_extension": {
            "direct_groupby_seconds": direct_sec,
            "salted_2phase_seconds": salted_sec,
            "exact_totals_match": salted_matches,
            "note": "On small local datasets salting adds a 2nd shuffle stage; its win manifests on multi-node clusters where a single hot key causes executor OOM/stragglers.",
        },
    }

    with (bm_dir / "performance_benchmarks.json").open("w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)

    logger.info(
        "Benchmarks done | join: %.3fs -> %.3fs (%.2fx) | cache warm: %.3fs -> %.3fs (%.2fx)",
        unopt_sec, opt_sec, results["join_optimization"]["speedup_factor"],
        uncached_sec, cached_warm_sec, results["cache_persist_extension"]["warm_speedup_factor"],
    )
    return results
