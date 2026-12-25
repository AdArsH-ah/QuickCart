"""Generate polished Matplotlib visualizations from QuickCart Spark output JSON/CSV files."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.utils.logger import PROJECT_ROOT, get_logger

logger = get_logger("quickcart.charts")

plt.rcParams.update({
    "figure.dpi": 150,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "font.size": 10,
})


def _load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def generate_all_charts() -> list[Path]:
    reports_dir = PROJECT_ROOT / "reports" / "analytics"
    bm_dir = PROJECT_ROOT / "reports" / "benchmarks"
    charts_dir = PROJECT_ROOT / "reports" / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []

    exec_summary = _load_json(reports_dir / "executive_summary.json")

    # 1. Monthly Net Sales Trend
    mdf = pd.DataFrame(exec_summary["monthly_sales"])
    fig, ax = plt.subplots(figsize=(9, 4.5))
    bars = ax.bar(mdf["order_month"], mdf["net_sales"] / 1e6, color="#2563eb", alpha=0.9)
    ax.plot(mdf["order_month"], mdf["net_sales"] / 1e6, color="#0f172a", marker="o", linewidth=1.8)
    ax.set_title("QuickCart Monthly Net Sales Trend (INR Millions)", fontweight="bold", pad=12)
    ax.set_xlabel("Order Month")
    ax.set_ylabel("Net Sales (Millions)")
    plt.xticks(rotation=30)
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.4, f"{b.get_height():.1f}M", ha="center", va="bottom", fontsize=8)
    p1 = charts_dir / "01_monthly_net_sales.png"
    fig.tight_layout()
    fig.savefig(p1)
    plt.close(fig)
    created.append(p1)

    # 2. Revenue by Category & Channel (Side-by-side)
    cdf = pd.DataFrame(exec_summary["revenue_by_category"]).sort_values("net_sales", ascending=True)
    chdf = pd.DataFrame(exec_summary["revenue_by_channel"])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"width_ratios": [1.5, 1]})
    ax1.barh(cdf["category"], cdf["net_sales"] / 1e6, color="#0d9488")
    ax1.set_title("Net Sales by Product Category (Millions)", fontweight="bold")
    ax1.set_xlabel("Net Sales (Millions)")
    colors = ["#2563eb", "#7c3aed", "#f59e0b"]
    ax2.pie(chdf["net_sales"], labels=chdf["channel"], autopct="%1.1f%%", startangle=140, colors=colors)
    ax2.set_title("Revenue Share by Sales Channel", fontweight="bold")
    p2 = charts_dir / "02_category_and_channel_revenue.png"
    fig.tight_layout()
    fig.savefig(p2)
    plt.close(fig)
    created.append(p2)

    # 3. Data Quality Breakdown
    dq = _load_json(reports_dir / "data_quality_report.json")
    idf = pd.DataFrame(dq["issue_breakdown"]).groupby("issue_code", as_index=False)["record_count"].sum()
    idf = idf.sort_values("record_count", ascending=True).tail(12)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(idf["issue_code"], idf["record_count"], color="#dc2626", alpha=0.85)
    ax.set_title("Top Rejected Data Quality Issues Across All Tables", fontweight="bold", pad=12)
    ax.set_xlabel("Rejected Record Count")
    p3 = charts_dir / "03_data_quality_issues.png"
    fig.tight_layout()
    fig.savefig(p3)
    plt.close(fig)
    created.append(p3)

    # 4. City Data Skew & Salting Mitigation (T01)
    ts_path = bm_dir / "troubleshooting_results.json"
    if ts_path.exists():
        ts = _load_json(ts_path)
        city_df = pd.DataFrame(ts["T01"]["city_distribution"])
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
        ax1.bar(city_df["city"], city_df["orders"], color="#ea580c")
        ax1.set_title(f"T01: Order Volume Skew by City ({ts['T01']['before_max_to_min_city_ratio']}x Ratio)", fontweight="bold")
        ax1.set_ylabel("Order Count")
        ax1.tick_params(axis="x", rotation=35)

        naive_p = ts["T01"]["before_partition_sizes_by_city"]
        salt_p = ts["T01"]["after_partition_sizes_salted_key"]
        idx = range(len(naive_p))
        w = 0.4
        ax2.bar([i - w / 2 for i in idx], naive_p, width=w, label="Naive city partition", color="#dc2626", alpha=0.85)
        ax2.bar([i + w / 2 for i in idx], salt_p, width=w, label="Salted key partition", color="#16a34a", alpha=0.85)
        ax2.set_title("T01 Fix: Partition Sizes Before vs After Salting", fontweight="bold")
        ax2.set_xlabel("Sorted Partition Index")
        ax2.set_ylabel("Rows per Partition")
        ax2.legend()
        p4 = charts_dir / "04_t01_skew_and_salting.png"
        fig.tight_layout()
        fig.savefig(p4)
        plt.close(fig)
        created.append(p4)

    # 5. Performance Benchmarks (Before vs After)
    bm_path = bm_dir / "performance_benchmarks.json"
    if bm_path.exists():
        bm = _load_json(bm_path)
        labels = ["Join Query\n(SortMerge vs Broadcast)", "3x Agg Queries\n(Uncached vs Warm Cache)"]
        before_vals = [
            bm["join_optimization"]["before_unoptimized_seconds"],
            bm["cache_persist_extension"]["three_queries_uncached_seconds"],
        ]
        after_vals = [
            bm["join_optimization"]["after_broadcast_pruned_seconds"],
            bm["cache_persist_extension"]["three_queries_warm_cache_seconds"],
        ]
        fig, ax = plt.subplots(figsize=(8, 4.5))
        x = [0, 1]
        w = 0.34
        b1 = ax.bar([i - w / 2 for i in x], before_vals, width=w, label="Before Optimization", color="#64748b")
        b2 = ax.bar([i + w / 2 for i in x], after_vals, width=w, label="After Optimization", color="#2563eb")
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_ylabel("Elapsed Time (seconds)")
        ax.set_title("Spark Performance Optimization: Measured Before vs After", fontweight="bold", pad=12)
        ax.legend()
        for b in list(b1) + list(b2):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.02, f"{b.get_height():.2f}s", ha="center", va="bottom", fontsize=9)
        p5 = charts_dir / "05_performance_before_after.png"
        fig.tight_layout()
        fig.savefig(p5)
        plt.close(fig)
        created.append(p5)

    logger.info("Generated %d charts in %s", len(created), charts_dir)
    return created


if __name__ == "__main__":
    generate_all_charts()
