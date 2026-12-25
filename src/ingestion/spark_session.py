"""SparkSession factory for QuickCart-PySpark (Mission 1)."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Dict, Optional

from pyspark.sql import SparkSession

from src.utils.logger import get_logger, load_config

logger = get_logger("quickcart.spark_session")


def _configure_runtime_env() -> None:
    """Ensure JAVA_HOME and PYSPARK_PYTHON are set cleanly across macOS/Linux."""
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)

    if not os.environ.get("JAVA_HOME"):
        candidates = [
            Path("/opt/homebrew/opt/openjdk@17/libexec/openjdk.jdk/Contents/Home"),
            Path("/Library/Java/JavaVirtualMachines/openjdk-17.jdk/Contents/Home"),
            Path("/usr/lib/jvm/java-17-openjdk-amd64"),
            Path("/usr/lib/jvm/java-11-openjdk-amd64"),
        ]
        for candidate in candidates:
            if candidate.exists():
                os.environ["JAVA_HOME"] = str(candidate)
                break


def create_spark_session(
    app_name: Optional[str] = None,
    master: Optional[str] = None,
    shuffle_partitions: Optional[int] = None,
    driver_memory: Optional[str] = None,
    extra_configs: Optional[Dict[str, str]] = None,
) -> SparkSession:
    """Build or reuse a configured SparkSession."""
    _configure_runtime_env()
    cfg = load_config().get("spark", {})

    name = app_name or cfg.get("app_name", "QuickCart-Data-Pipeline")
    master_url = master or cfg.get("master", "local[*]")
    partitions = str(shuffle_partitions if shuffle_partitions is not None else cfg.get("shuffle_partitions", 8))
    drv_mem = driver_memory or cfg.get("driver_memory", "4g")
    tz = cfg.get("sql_session_timezone", "UTC")
    aqe = "true" if cfg.get("adaptive_enabled", True) else "false"

    builder = (
        SparkSession.builder
        .appName(name)
        .master(master_url)
        .config("spark.driver.memory", drv_mem)
        .config("spark.driver.bindAddress", "127.0.0.1")
        .config("spark.driver.host", "127.0.0.1")
        .config("spark.sql.shuffle.partitions", partitions)
        .config("spark.sql.session.timeZone", tz)
        .config("spark.sql.adaptive.enabled", aqe)
        .config("spark.sql.sources.partitionOverwriteMode", "dynamic")
        .config("spark.sql.parquet.compression.codec", "snappy")
        .config("spark.ui.enabled", "false")
    )

    if extra_configs:
        for k, v in extra_configs.items():
            builder = builder.config(k, v)

    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    logger.info("SparkSession ready | version=%s | master=%s | shuffle.partitions=%s", spark.version, master_url, partitions)
    return spark
