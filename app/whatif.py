"""Backend helpers for Dashboard What-If simulation, ROI calculation, and 3D replay."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from config import CONFIG, PickingConfig, PolicyConfig, SimulationConfig, TruckConfig, WarehouseConfig
from src.policies.slotting import affinity_slotting, build_cooccurrence
from src.replay.events import EventLogger, read_events, slice_event_window
from src.replay.export import (
    build_replay_bundle,
    render_comparison_replay_html,
    render_replay_html,
)
from src.replay.layout import build_layout
from src.simulation.engine import Policies, StochasticStreams, run_simulation

__all__ = [
    "compute_roi",
    "run_whatif_comparison",
    "build_dashboard_replay_html",
    "build_dashboard_comparison_replay_html",
]

_ROOT = Path(__file__).resolve().parents[1]
_FIXTURE_DIR = _ROOT / "tests" / "fixtures" / "replay_mini"


def compute_roi(
    *,
    orders_per_day: float,
    baseline_on_time: float,
    optimized_on_time: float,
    late_penalty_per_order: float,
    picker_hourly_cost: float,
    shift_hours: float = 17.0,
    working_days_per_year: int = 300,
    n_pickers_baseline: int = 4,
    n_pickers_custom: int = 4,
    n_load_teams_baseline: int = 2,
    n_load_teams_custom: int = 2,
    capacity_gain_pct: float = 0.0,
) -> dict[str, float]:
    """Translate service-level and throughput deltas into annualized financial impact."""
    annual_orders = float(orders_per_day) * float(working_days_per_year)
    annual_misses_baseline = annual_orders * (1.0 - float(baseline_on_time))
    annual_misses_custom = annual_orders * (1.0 - float(optimized_on_time))
    annual_misses_avoided = annual_misses_baseline - annual_misses_custom
    annual_sla_savings = annual_misses_avoided * float(late_penalty_per_order)

    annual_hours_per_head = float(shift_hours) * float(working_days_per_year)
    headcount_delta = (int(n_pickers_custom) - int(n_pickers_baseline)) + (
        int(n_load_teams_custom) - int(n_load_teams_baseline)
    )
    annual_labor_cost_delta = headcount_delta * annual_hours_per_head * float(picker_hourly_cost)
    net_annual_value = annual_sla_savings - annual_labor_cost_delta

    equivalent_pickers_saved = float(n_pickers_baseline) * (float(capacity_gain_pct) / 100.0)
    capacity_avoided_labor_value = (
        equivalent_pickers_saved * annual_hours_per_head * float(picker_hourly_cost)
    )

    return {
        "annual_orders": annual_orders,
        "annual_misses_baseline": annual_misses_baseline,
        "annual_misses_custom": annual_misses_custom,
        "annual_misses_avoided": annual_misses_avoided,
        "annual_sla_savings": annual_sla_savings,
        "headcount_delta": float(headcount_delta),
        "annual_labor_cost_delta": annual_labor_cost_delta,
        "net_annual_value": net_annual_value,
        "equivalent_pickers_saved": equivalent_pickers_saved,
        "capacity_avoided_labor_value": capacity_avoided_labor_value,
    }


def _slice_tables_for_window(
    tables: dict[str, pd.DataFrame], start_day: int, end_day: int
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    orders = tables["orders"]
    win_orders = orders[(orders["day"] >= start_day) & (orders["day"] < end_day)].copy()
    order_ids = set(win_orders["order_id"])
    win_lines = tables["order_lines"][tables["order_lines"]["order_id"].isin(order_ids)].copy()
    receipts = tables["putaway_receipts"]
    win_receipts = receipts[
        (receipts["day"] >= start_day) & (receipts["day"] < end_day)
    ].copy()
    return win_orders, win_lines, win_receipts


def run_whatif_comparison(
    tables: dict[str, pd.DataFrame],
    context: Any,
    *,
    n_pickers: int = 4,
    n_load_teams: int = 2,
    release_horizon_h: float = 24.0,
    staging_capacity: int = 300,
    slotting: str = "urgency",
    dispatch: str = "triage",
    batching: str = "savings",
    routing: str = "nn_2opt",
    loading: str = "triage",
    cross_train_loading: bool = False,
    wave_schedule_h: tuple[float, ...] | None = None,
    zone_picking: bool = False,
    zone_strategy: str = "contiguous",
    shared_putaway_labor: bool = False,
    replenishment_enabled: bool = False,
    proactive_replenishment: bool = False,
    eval_days: int = 7,
    seed: int | None = None,
    warehouse_cfg: WarehouseConfig | None = None,
    base_sim_cfg: SimulationConfig | None = None,
    picking_cfg: PickingConfig | None = None,
    truck_cfg: TruckConfig | None = None,
) -> dict[str, Any]:
    """Run a fast paired Baseline vs Custom What-If comparison over ``eval_days``."""
    warehouse_cfg = warehouse_cfg or CONFIG.warehouse
    base_sim_cfg = base_sim_cfg or CONFIG.simulation
    picking_cfg = picking_cfg or CONFIG.picking
    truck_cfg = truck_cfg or CONFIG.truck
    seed = int(base_sim_cfg.seed if seed is None else seed)

    meta = tables["_meta"].iloc[0]
    meta_start_day = int(meta.window_start_day)
    warmup_days = min(2, max(1, base_sim_cfg.warmup_days))
    eval_start_day = meta_start_day + base_sim_cfg.training_days + base_sim_cfg.warmup_days
    slice_start_day = max(meta_start_day, eval_start_day - warmup_days)
    actual_warmup = eval_start_day - slice_start_day
    slice_end_day = eval_start_day + int(eval_days)

    win_orders, win_lines, win_receipts = _slice_tables_for_window(
        tables, slice_start_day, slice_end_day
    )
    sim_cfg = dataclasses.replace(
        base_sim_cfg,
        training_days=0,
        warmup_days=actual_warmup,
        evaluation_days=int(eval_days),
    )

    if slotting == "abc":
        custom_assign = context.abc_assignment
    elif slotting == "affinity_0.5":
        catalog = tables["sku_catalog"]
        cooc = build_cooccurrence(
            tables["orders"],
            tables["order_lines"],
            origin_h=meta_start_day * 24.0,
            training_end_s=float(base_sim_cfg.training_end_s),
        )
        scores = (
            context.forecast_visits.reindex(catalog["sku_id"], fill_value=0.0).to_numpy(float)
            * (
                1.0
                + CONFIG.policy.urgency_beta
                * context.urgency_share.reindex(catalog["sku_id"], fill_value=0.0).to_numpy(float)
            )
        )
        custom_assign = affinity_slotting(
            catalog, tables["warehouse_slots"], scores, cooc, alpha=0.5
        )
    else:
        custom_assign = context.urgency_assignment

    max_pickers = max(int(picking_cfg.n_pickers), int(n_pickers))
    streams = StochasticStreams.build(
        (sim_cfg.window_days + 2) * 86400.0,
        max_pickers,
        seed + 777,
        picking_cfg,
    )

    base_res = run_simulation(
        slots=tables["warehouse_slots"],
        catalog=tables["sku_catalog"],
        orders=win_orders,
        order_lines=win_lines,
        receipts=win_receipts,
        truck_schedule=tables["trucks"],
        policies=Policies(
            slot_assignment=context.abc_assignment,
            dispatch="edd",
            batching="sequential",
            routing="s_shape",
            loading="fifo",
            name="whatif_baseline",
        ),
        streams=streams,
        window_start_day=slice_start_day,
        sim_cfg=sim_cfg,
        picking_cfg=picking_cfg,
        truck_cfg=truck_cfg,
        warehouse_cfg=warehouse_cfg,
    )

    custom_picking = dataclasses.replace(picking_cfg, n_pickers=int(n_pickers))
    custom_truck = dataclasses.replace(
        truck_cfg,
        n_load_teams=int(n_load_teams),
        staging_capacity_orders=int(staging_capacity),
    )
    custom_policy_cfg: PolicyConfig = dataclasses.replace(
        CONFIG.policy, release_horizon_h=float(release_horizon_h)
    )

    custom_res = run_simulation(
        slots=tables["warehouse_slots"],
        catalog=tables["sku_catalog"],
        orders=win_orders,
        order_lines=win_lines,
        receipts=win_receipts,
        truck_schedule=tables["trucks"],
        policies=Policies(
            slot_assignment=custom_assign,
            dispatch=dispatch,
            batching=batching,
            routing=routing,
            loading=loading,
            cross_train_loading=bool(cross_train_loading),
            wave_schedule_h=wave_schedule_h,
            zone_picking=bool(zone_picking),
            zone_strategy=str(zone_strategy),
            shared_putaway_labor=bool(shared_putaway_labor),
            replenishment_enabled=bool(replenishment_enabled),
            proactive_replenishment=bool(proactive_replenishment),
            name="whatif_custom",
        ),
        streams=streams,
        window_start_day=slice_start_day,
        sim_cfg=sim_cfg,
        picking_cfg=custom_picking,
        truck_cfg=custom_truck,
        policy_cfg=custom_policy_cfg,
        warehouse_cfg=warehouse_cfg,
    )

    return {
        "baseline": base_res.kpis,
        "custom": custom_res.kpis,
        "eval_days": int(eval_days),
    }


def build_dashboard_replay_html(
    source: str = "fixture",
    tables: dict[str, pd.DataFrame] | None = None,
    context: Any = None,
    *,
    scenario: str = "optimized",
    days: int = 1,
) -> tuple[str, dict[str, Any]]:
    """Render an offline 3D replay HTML viewer from ``replay_mini`` or a live simulation slice."""
    if source == "fixture":
        layout = json.loads((_FIXTURE_DIR / "layout.json").read_text(encoding="utf-8"))
        events = read_events(_FIXTURE_DIR / "events.jsonl")
        meta = json.loads((_FIXTURE_DIR / "run_meta.json").read_text(encoding="utf-8"))
        bundle = build_replay_bundle(events, layout, meta)
        return render_replay_html(bundle), bundle

    if tables is None or context is None:
        raise ValueError("Live replay requires loaded tables and context")

    meta_row = tables["_meta"].iloc[0]
    meta_start_day = int(meta_row.window_start_day)
    eval_start_day = (
        meta_start_day + CONFIG.simulation.training_days + CONFIG.simulation.warmup_days
    )
    slice_start_day = eval_start_day - 1
    slice_end_day = eval_start_day + int(days)

    win_orders, win_lines, win_receipts = _slice_tables_for_window(
        tables, slice_start_day, slice_end_day
    )
    sim_cfg = dataclasses.replace(
        CONFIG.simulation, training_days=0, warmup_days=1, evaluation_days=int(days)
    )
    pol = (
        Policies(
            slot_assignment=context.urgency_assignment,
            dispatch="triage",
            batching="savings",
            routing="nn_2opt",
            loading="triage",
            name="optimized",
        )
        if scenario == "optimized"
        else Policies(slot_assignment=context.abc_assignment, name="baseline")
    )

    logger = EventLogger()
    streams = StochasticStreams.build(
        (sim_cfg.window_days + 2) * 86400.0,
        CONFIG.picking.n_pickers,
        CONFIG.simulation.seed + 777,
        CONFIG.picking,
    )
    run_simulation(
        slots=tables["warehouse_slots"],
        catalog=tables["sku_catalog"],
        orders=win_orders,
        order_lines=win_lines,
        receipts=win_receipts,
        truck_schedule=tables["trucks"],
        policies=pol,
        streams=streams,
        window_start_day=slice_start_day,
        event_log=logger,
        sim_cfg=sim_cfg,
    )

    layout = build_layout(tables["warehouse_slots"], CONFIG.warehouse, CONFIG.truck)
    events = slice_event_window(
        logger.to_dataframe(),
        float(sim_cfg.measure_start_s),
        float(sim_cfg.measure_end_s),
    )
    bundle = build_replay_bundle(
        events,
        layout,
        {"run_id": f"live_{days}d", "scenario": scenario},
    )
    return render_replay_html(bundle), bundle


def build_dashboard_comparison_replay_html(
    tables: dict[str, pd.DataFrame],
    context: Any,
    *,
    days: int = 1,
    left_label: str = "Baseline",
    right_label: str = "Optimised",
) -> tuple[str, dict[str, Any]]:
    """Run paired baseline vs optimised slices and render side-by-side 3D comparison HTML."""
    _, left_bundle = build_dashboard_replay_html(
        "live", tables=tables, context=context, scenario="baseline", days=days
    )
    _, right_bundle = build_dashboard_replay_html(
        "live", tables=tables, context=context, scenario="optimized", days=days
    )
    html_str = render_comparison_replay_html(
        left_bundle,
        right_bundle,
        left_label=left_label,
        right_label=right_label,
    )
    return html_str, {"left": left_bundle, "right": right_bundle}
