"""Reusable PySpark validation primitives (Mission 2, Stage 4).

Uses Spark 4 ANSI-safe try_cast / try_to_date expressions so malformed strings
(such as '2025/13/45' or 'not-a-date') never crash distributed jobs and are
instead cleanly routed to rejected DataFrames with explicit rejection reasons.
"""

from __future__ import annotations

from typing import List

from pyspark.sql import Column, DataFrame
from pyspark.sql import functions as F
from pyspark.sql.window import Window

ISO_DATE_REGEX = r"^\d{4}-\d{2}-\d{2}$"


def is_blank(col_name: str) -> Column:
    """True if a string column is NULL or whitespace-only."""
    return F.col(col_name).isNull() | (F.trim(F.col(col_name)) == "")


def safe_to_date(col_name: str, fmt: str = "yyyy-MM-dd") -> Column:
    """ANSI-safe date parser that returns NULL for invalid/malformed dates."""
    trimmed = F.trim(F.col(col_name))
    return (
        F.when(trimmed.rlike(ISO_DATE_REGEX), F.expr(f"try_to_date(trim(`{col_name}`), '{fmt}')"))
        .otherwise(F.lit(None).cast("date"))
    )


def safe_to_int(col_name: str) -> Column:
    """ANSI-safe integer parser that returns NULL for non-integer strings."""
    return F.expr(f"try_cast(trim(`{col_name}`) as int)")


def safe_to_double(col_name: str) -> Column:
    """ANSI-safe double parser that returns NULL for non-numeric strings."""
    return F.expr(f"try_cast(trim(`{col_name}`) as double)")


def combine_reasons(rules: List[tuple[Column, str]]) -> Column:
    """Build a linear O(N) semicolon-delimited reason expression from (condition, label) pairs.

    Using concat_ws over when(cond, label) avoids nested Catalyst AST exponential blowup
    because each condition is referenced exactly once and concat_ws skips NULLs automatically.
    """
    return F.concat_ws(";", *[F.when(cond, F.lit(label)) for cond, label in rules])


def append_reason(reason_col: Column, condition: Column, label: str) -> Column:
    """Linearly append a label using nullif + concat_ws (safe against AST blowup)."""
    return F.concat_ws(";", F.nullif(reason_col, F.lit("")), F.when(condition, F.lit(label)))


def tag_duplicates(
    df: DataFrame,
    business_key_cols: List[str],
    payload_cols: List[str],
    order_cols: List[str] | None = None,
) -> DataFrame:
    """Non-destructively classify exact duplicates and conflicting business-key duplicates.

    Adds two columns:
      - __dup_type: 'UNIQUE' | 'EXACT_DUPLICATE' | 'KEY_CONFLICT_DUPLICATE'
      - __key_occurrence_count: total rows sharing the same business key
    """
    row_hash = F.sha2(F.concat_ws("||", *[F.coalesce(F.trim(F.col(c).cast("string")), F.lit("<NULL>")) for c in payload_cols]), 256)
    exact_win = Window.partitionBy(row_hash).orderBy(*[F.col(c).asc_nulls_last() for c in business_key_cols])
    sort_cols = order_cols if order_cols else business_key_cols
    key_win = Window.partitionBy(*business_key_cols).orderBy(*[F.col(c).asc_nulls_last() for c in sort_cols])
    key_count_win = Window.partitionBy(*business_key_cols)

    return (
        df.withColumn("__row_hash", row_hash)
        .withColumn("__exact_rn", F.row_number().over(exact_win))
        .withColumn("__key_count", F.count(F.lit(1)).over(key_count_win))
        .withColumn(
            "__dup_type",
            F.when(F.col("__exact_rn") > 1, F.lit("EXACT_DUPLICATE"))
            .otherwise(F.lit("CHECK_KEY")),
        )
        # Re-rank among distinct payloads sharing the same business key
        .withColumn(
            "__distinct_key_rn",
            F.when(
                F.col("__dup_type") == "CHECK_KEY",
                F.row_number().over(
                    Window.partitionBy(*business_key_cols, F.col("__dup_type") == "CHECK_KEY")
                    .orderBy(*[F.col(c).asc_nulls_last() for c in sort_cols], F.col("__row_hash").asc())
                ),
            ).otherwise(F.lit(None)),
        )
        .withColumn(
            "__dup_type",
            F.when(F.col("__dup_type") == "EXACT_DUPLICATE", F.lit("EXACT_DUPLICATE"))
            .when(F.col("__distinct_key_rn") > 1, F.lit("KEY_CONFLICT_DUPLICATE"))
            .otherwise(F.lit("UNIQUE")),
        )
        .withColumnRenamed("__key_count", "__key_occurrence_count")
        .drop("__row_hash", "__exact_rn", "__distinct_key_rn")
    )


def summarize_issues_by_reason(rejected_df: DataFrame, dataset_name: str) -> DataFrame:
    """Explode semicolon-delimited rejection_reason into per-issue counts."""
    return (
        rejected_df
        .withColumn("issue_code", F.explode(F.split(F.col("rejection_reason"), ";")))
        .filter(F.col("issue_code") != "")
        .groupBy(F.lit(dataset_name).alias("dataset"), F.col("issue_code"))
        .agg(F.count(F.lit(1)).alias("record_count"))
        .orderBy(F.desc("record_count"))
    )
