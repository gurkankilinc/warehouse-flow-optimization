"""Lightweight, leakage-free cold-start context for dashboard interactivity.

Provides a drop-in counterpart to :class:`src.experiments.pipeline.Context`
without training LightGBM models or running a full baseline simulation. All
statistics are computed strictly prior to the training cut-off date so that
evaluation-period demand and orders never leak into slotting decisions.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from config import CONFIG
from src.policies.slotting import abc_slotting, urgency_slotting

__all__ = ["LightweightContext", "build_lightweight_context"]

_TRAIL_WINDOW_DAYS = 28


@dataclass
class LightweightContext:
    """Fast heuristic context compatible with What-If and replay helpers."""

    tables: dict[str, pd.DataFrame]
    abc_assignment: pd.DataFrame
    urgency_assignment: pd.DataFrame
    forecast_visits: pd.Series
    urgency_share: pd.Series
    window_start_day: int
    pick_time_model: object | None = None
    risk_model: object | None = None
    is_lightweight: bool = True


def _resolve_start_date(meta: pd.Series) -> pd.Timestamp:
    if "start_date" in meta.index and pd.notna(meta["start_date"]):
        return pd.Timestamp(meta["start_date"])
    return pd.Timestamp(CONFIG.demand.start_date)


def _trailing_mean_visits(
    daily_demand: pd.DataFrame,
    catalog: pd.DataFrame,
    as_of: pd.Timestamp,
    window_days: int = _TRAIL_WINDOW_DAYS,
) -> pd.Series:
    """Trailing ``window_days`` mean daily demand per SKU strictly before ``as_of``."""
    sku_index = catalog["sku_id"]
    if daily_demand.empty:
        return pd.Series(0.0, index=sku_index, dtype=float)

    dates = pd.to_datetime(daily_demand["date"])
    window_start = as_of - pd.Timedelta(days=window_days)
    recent = daily_demand[(dates >= window_start) & (dates < as_of)]
    if recent.empty:
        return pd.Series(0.0, index=sku_index, dtype=float)

    totals = recent.groupby("sku_id")["demand"].sum()
    mean_daily = totals.astype(float) / float(window_days)
    return mean_daily.reindex(sku_index, fill_value=0.0).astype(float)


def _training_urgency_share(
    orders: pd.DataFrame,
    order_lines: pd.DataFrame,
    catalog: pd.DataFrame,
    cutoff_h: float,
) -> pd.Series:
    """Per-SKU fraction of order lines with ``SAME_DAY`` service before ``cutoff_h``."""
    sku_index = catalog["sku_id"]
    if orders.empty or order_lines.empty:
        return pd.Series(0.0, index=sku_index, dtype=float)

    train_orders = orders[orders["created_h"] < cutoff_h]
    if train_orders.empty:
        return pd.Series(0.0, index=sku_index, dtype=float)

    lines = order_lines.merge(
        train_orders[["order_id", "service_level"]], on="order_id", how="inner"
    )
    if lines.empty:
        return pd.Series(0.0, index=sku_index, dtype=float)

    total = lines.groupby("sku_id").size()
    same_day = lines[lines["service_level"] == "SAME_DAY"].groupby("sku_id").size()
    share = (same_day.reindex(total.index, fill_value=0) / total).astype(float)
    return share.reindex(sku_index, fill_value=0.0).astype(float)


def build_lightweight_context(tables: dict[str, pd.DataFrame]) -> LightweightContext:
    """Build a leakage-free :class:`LightweightContext` in under one second."""
    meta = tables["_meta"].iloc[0]
    window_start_day = int(meta["window_start_day"])
    start_date = _resolve_start_date(meta)

    training_days = int(CONFIG.simulation.training_days)
    cutoff_day = window_start_day + training_days
    as_of = start_date + pd.Timedelta(days=cutoff_day)
    cutoff_h = cutoff_day * 24.0

    catalog = tables["sku_catalog"]
    slots = tables["warehouse_slots"]
    daily_demand = tables["daily_demand"]
    orders = tables["orders"]
    order_lines = tables["order_lines"]

    abc_assignment = abc_slotting(catalog, slots, daily_demand, as_of=as_of)
    forecast_visits = _trailing_mean_visits(daily_demand, catalog, as_of)
    urgency_share = _training_urgency_share(orders, order_lines, catalog, cutoff_h)
    urgency_assignment = urgency_slotting(catalog, slots, forecast_visits, urgency_share)

    return LightweightContext(
        tables=tables,
        abc_assignment=abc_assignment,
        urgency_assignment=urgency_assignment,
        forecast_visits=forecast_visits,
        urgency_share=urgency_share,
        window_start_day=window_start_day,
        pick_time_model=None,
        risk_model=None,
        is_lightweight=True,
    )
