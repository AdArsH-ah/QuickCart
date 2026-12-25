"""Extension 6: Advanced cross-field & statistical data quality rules.

Detects soft anomalies that pass basic schema/range validation:
1. Unit price anomaly vs product catalog list_price (ratio outside [0.30, 2.50]).
2. Category-level Z-score outliers on net_sales (|z| > 3.5).
3. Payment-vs-order amount tolerance mismatches (for paid orders).
"""

from __future__ import annotations

from typing import Any, Dict

from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql.window import Window

from src.utils.logger import get_logger, load_config

logger = get_logger("quickcart.advanced_dq")


def flag_advanced_anomalies(
    integrated_df: DataFrame,
    cfg: Dict[str, Any] | None = None,
) -> tuple[DataFrame, Dict[str, int]]:
    """Annotate integrated order rows with advanced DQ flags and return summary counts."""
    config = cfg or load_config()
    q_cfg = config["quality"]
    low_ratio = float(q_cfg["price_anomaly_ratio_low"])
    high_ratio = float(q_cfg["price_anomaly_ratio_high"])
    pay_tol = float(q_cfg["payment_tolerance"])

    cat_win = Window.partitionBy("category")
    df = (
        integrated_df
        .withColumn("__price_ratio", F.when(F.col("list_price") > 0, F.col("unit_price") / F.col("list_price")))
        .withColumn(
            "flag_price_anomaly",
            (F.col("__price_ratio") < low_ratio) | (F.col("__price_ratio") > high_ratio),
        )
        .withColumn("__cat_mean", F.avg("net_sales").over(cat_win))
        .withColumn("__cat_std", F.stddev("net_sales").over(cat_win))
        .withColumn(
            "__net_sales_zscore",
            F.when(F.col("__cat_std") > 0, (F.col("net_sales") - F.col("__cat_mean")) / F.col("__cat_std")).otherwise(F.lit(0.0)),
        )
        .withColumn("flag_sales_outlier", F.abs(F.col("__net_sales_zscore")) > 3.5)
        .withColumn(
            "flag_payment_mismatch",
            (F.col("has_payment") == True)
            & (F.col("payment_status_primary") == "SUCCESS")
            & (F.abs(F.col("total_paid_amount") - F.col("net_sales")) > pay_tol),
        )
        .withColumn(
            "flag_long_delivery",
            F.col("delivery_days").isNotNull() & (F.col("delivery_days") > 12),
        )
        .drop("__price_ratio", "__cat_mean", "__cat_std")
    )

    counts_row = df.agg(
        F.sum(F.when(F.col("flag_price_anomaly"), 1).otherwise(0)).alias("price_anomaly_count"),
        F.sum(F.when(F.col("flag_sales_outlier"), 1).otherwise(0)).alias("sales_outlier_count"),
        F.sum(F.when(F.col("flag_payment_mismatch"), 1).otherwise(0)).alias("payment_mismatch_count"),
        F.sum(F.when(F.col("flag_long_delivery"), 1).otherwise(0)).alias("long_delivery_count"),
    ).first().asDict()

    summary = {k: int(v or 0) for k, v in counts_row.items()}
    logger.info("Advanced DQ flags computed: %s", summary)
    return df, summary
