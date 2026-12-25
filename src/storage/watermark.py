"""Extension 2: Incremental processing checkpoint and watermark state manager."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from src.utils.logger import get_logger

logger = get_logger("quickcart.watermark")


class WatermarkManager:
    """Persists batch execution watermarks so reruns remain idempotent and incremental."""

    def __init__(self, checkpoint_dir: str | Path, state_file: str = "pipeline_watermark.json"):
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.state_path = self.checkpoint_dir / state_file

    def load_state(self) -> Dict[str, Any]:
        """Load persisted watermark state or return an empty default."""
        if not self.state_path.exists():
            return {
                "last_processed_order_date": None,
                "processed_batches": [],
                "run_history": [],
            }
        with self.state_path.open("r", encoding="utf-8") as fh:
            return json.load(fh)

    def save_state(self, state: Dict[str, Any]) -> None:
        """Atomically persist watermark JSON state."""
        tmp = self.state_path.with_suffix(".tmp")
        with tmp.open("w", encoding="utf-8") as fh:
            json.dump(state, fh, indent=2)
        tmp.replace(self.state_path)

    def reset(self) -> None:
        """Clear checkpoint state for a clean full refresh."""
        if self.state_path.exists():
            self.state_path.unlink()
        logger.info("Reset watermark state at %s", self.state_path)

    def filter_incremental_orders(
        self,
        orders_df: DataFrame,
        date_col: str = "order_date",
        strict: bool = True,
    ) -> tuple[DataFrame, str | None]:
        """Filter orders newer than last_processed_order_date if a watermark exists."""
        state = self.load_state()
        wm = state.get("last_processed_order_date")
        if not wm:
            return orders_df, None
        op = F.col(date_col) > F.to_date(F.lit(wm)) if strict else F.col(date_col) >= F.to_date(F.lit(wm))
        filtered = orders_df.filter(op)
        logger.info("Applied watermark filter (%s %s %s)", date_col, ">" if strict else ">=", wm)
        return filtered, wm

    def advance_watermark(
        self,
        batch_id: str,
        new_max_date: str | None,
        rows_processed: int,
        mode: str = "incremental",
    ) -> Dict[str, Any]:
        """Record completed batch execution and advance the high-watermark date."""
        state = self.load_state()
        prev_wm = state.get("last_processed_order_date")
        if new_max_date and (not prev_wm or new_max_date > prev_wm):
            state["last_processed_order_date"] = new_max_date

        batches: List[str] = state.get("processed_batches", [])
        if batch_id not in batches:
            batches.append(batch_id)
        state["processed_batches"] = batches

        state.setdefault("run_history", []).append({
            "batch_id": batch_id,
            "mode": mode,
            "rows_processed": rows_processed,
            "previous_watermark": prev_wm,
            "new_watermark": state["last_processed_order_date"],
            "completed_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        })
        self.save_state(state)
        logger.info("Watermark updated: batch=%s | prev=%s | new=%s | rows=%d", batch_id, prev_wm, state["last_processed_order_date"], rows_processed)
        return state
