"""Tests for Phase 5B simulation realism features and operations study CLI."""

from __future__ import annotations

import dataclasses
import math
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from config import CONFIG
from src.calibration.fit_parameters import fallback_params
from src.experiments.operations_study import summarise_operations
import src.policies.routing as routing_mod
from src.policies.slotting import abc_slotting
from src.replay.contract import validate_events, validate_layout
from src.replay.events import EventLogger
from src.replay.layout import build_layout
from src.simulation.catalog import build_catalog
from src.simulation.engine import (
    Policies,
    StochasticStreams,
    _resolve_routing_fn,
    run_simulation,
)
from src.simulation.orders import generate_demand_and_orders
from src.simulation.trucks import build_truck_schedule
from src.simulation.warehouse import build_slots

SMALL_WAREHOUSE = dataclasses.replace(
    CONFIG.warehouse, n_aisles=4, bays_per_aisle=6, levels=2, cold_zone_aisles=(0,)
)
SMALL_CATALOG = dataclasses.replace(CONFIG.catalog, n_skus=40)
SMALL_DEMAND = dataclasses.replace(CONFIG.demand, history_days=40, base_orders_per_day=24.0)
SMALL_SIM = dataclasses.replace(CONFIG.simulation, training_days=4, warmup_days=1, evaluation_days=5)
SMALL_PICKING = dataclasses.replace(CONFIG.picking, n_pickers=2, n_putaway_workers=1)


def _small_world(seed: int = 31):
    rng = np.random.default_rng(seed)
    cal = fallback_params()
    slots = build_slots(SMALL_WAREHOUSE)
    catalog = build_catalog(cal, rng, SMALL_CATALOG, SMALL_DEMAND)
    gen = generate_demand_and_orders(
        catalog, cal, rng, demand_cfg=SMALL_DEMAND, sim_cfg=SMALL_SIM
    )
    trucks = build_truck_schedule(SMALL_DEMAND.history_days + 3, rng)
    assign = abc_slotting(catalog, slots, gen.daily_demand)
    return slots, catalog, gen, trucks, assign


def _run_small(
    world,
    *,
    seed: int = 77,
    event_log: EventLogger | None = None,
    trace_interval_h: float | None = None,
    **policy_kw,
):
    slots, catalog, gen, trucks, assign = world
    horizon_s = (SMALL_SIM.window_days + 2) * 86400.0
    policies = Policies(
        slot_assignment=assign,
        dispatch="triage",
        batching="savings",
        routing="nn_2opt",
        loading="triage",
        **policy_kw,
    )
    streams = StochasticStreams.build(horizon_s, SMALL_PICKING.n_pickers, seed, SMALL_PICKING)
    return run_simulation(
        slots=slots,
        catalog=catalog,
        orders=gen.orders,
        order_lines=gen.order_lines,
        receipts=gen.receipts,
        truck_schedule=trucks,
        policies=policies,
        streams=streams,
        window_start_day=gen.window_start_day,
        trace_interval_h=trace_interval_h,
        event_log=event_log,
        sim_cfg=SMALL_SIM,
        picking_cfg=SMALL_PICKING,
        warehouse_cfg=SMALL_WAREHOUSE,
    )


def test_default_policies_backwards_compatibility():
    world = _small_world()
    r1 = _run_small(world)
    r2 = _run_small(
        world,
        wave_schedule_h=None,
        zone_picking=False,
        shared_putaway_labor=False,
        replenishment_enabled=False,
    )
    assert r1.kpis == r2.kpis
    assert r1.kpis["replenishment_tasks"] == 0
    assert r1.kpis["consolidation_events"] == 0
    assert r1.kpis["shared_putaway_hours"] == 0.0
    assert r1.kpis["putaway_wait_mean_s"] == 0.0
    pd.testing.assert_frame_equal(r1.orders, r2.orders)
    pd.testing.assert_frame_equal(r1.tours, r2.tours)
    pd.testing.assert_frame_equal(r1.trucks, r2.trucks)
    pd.testing.assert_frame_equal(r1.putaway, r2.putaway)


def test_resolve_routing_fn():
    assert _resolve_routing_fn("s_shape") is routing_mod.route_s_shape
    assert _resolve_routing_fn("nn_2opt") is routing_mod.route_nn_2opt

    def _dummy_route(stop_x, stop_y, dock_x=0.0, cross_aisle_ys=None):
        return np.arange(len(stop_x)), 0.0

    setattr(routing_mod, "route_custom_dyn", _dummy_route)
    try:
        assert _resolve_routing_fn("custom_dyn") is _dummy_route
    finally:
        delattr(routing_mod, "route_custom_dyn")

    with pytest.raises(KeyError):
        _resolve_routing_fn("nonexistent_routing_rule")


def test_planned_wave_release_gates_orders_until_wave():
    world = _small_world()
    slots, _, _, _, _ = world
    waves = (6.0, 10.0, 14.0, 18.0)
    logger = EventLogger()
    res = _run_small(world, wave_schedule_h=waves, trace_interval_h=1.0, event_log=logger)

    def next_wave_s(created_s: float) -> float:
        day = math.floor(created_s / 86400.0)
        for d in (day, day + 1):
            for h in waves:
                t = d * 86400.0 + h * 3600.0
                if t >= created_s:
                    return t
        return created_s

    picked = res.orders.dropna(subset=["first_pick_s"])
    assert len(picked) > 0
    min_pick = picked["created_s"].map(next_wave_s)
    assert (picked["first_pick_s"] >= min_pick - 1e-6).all()
    assert not res.trace.empty
    assert (res.trace["releasable"] <= res.trace["pending"]).all()

    layout = build_layout(slots, SMALL_WAREHOUSE, CONFIG.truck)
    assert validate_layout(layout) == []
    assert validate_events(logger.to_dataframe(), layout) == []


def test_zone_picking_restricts_pickers_and_consolidates():
    world = _small_world()
    slots, _, _, _, _ = world
    logger = EventLogger()
    res = _run_small(
        world,
        zone_picking=True,
        n_zones=2,
        zone_consolidation_s=45.0,
        event_log=logger,
    )

    assert res.kpis["consolidation_events"] > 0
    assert res.kpis["orders_measured"] > 0
    assert res.kpis["shipped_rate"] > 0.5

    events = logger.to_dataframe()
    layout = build_layout(slots, SMALL_WAREHOUSE, CONFIG.truck)
    assert validate_events(events, layout) == []

    slot_aisle_map = slots.set_index("slot_id")["aisle"].to_dict()
    pick_tasks = events[(events["type"] == "TASK_CONFIRMED") & (events["wo_type"] == "PICK")]
    assert not pick_tasks.empty
    p0_aisles = {slot_aisle_map[b] for b in pick_tasks.loc[pick_tasks["actor_id"] == "P01", "bin_id"]}
    p1_aisles = {slot_aisle_map[b] for b in pick_tasks.loc[pick_tasks["actor_id"] == "P02", "bin_id"]}
    assert p0_aisles <= {0, 1}
    assert p1_aisles <= {2, 3}


def test_shared_putaway_labor_tracks_hours_and_wait():
    world = _small_world()
    slots, _, _, _, _ = world
    logger = EventLogger()
    res = _run_small(world, shared_putaway_labor=True, event_log=logger)

    assert res.kpis["shared_putaway_hours"] > 0.0
    assert res.kpis["putaway_wait_mean_s"] >= 0.0
    assert len(res.putaway) > 0

    events = logger.to_dataframe()
    layout = build_layout(slots, SMALL_WAREHOUSE, CONFIG.truck)
    assert validate_events(events, layout) == []
    pa_tasks = events[(events["type"] == "TASK_CONFIRMED") & (events["wo_type"] == "PUTAWAY")]
    assert not pa_tasks.empty
    assert set(pa_tasks["actor_id"]).issubset({"P01", "P02"})


def test_reserve_replenishment_triggers_tasks():
    world = _small_world()
    res = _run_small(
        world,
        replenishment_enabled=True,
        pick_face_capacity_units=20.0,
        replenishment_time_s=60.0,
    )
    assert res.kpis["replenishment_tasks"] > 0
    picked = res.orders.dropna(subset=["first_pick_s", "staged_s"])
    assert (picked["staged_s"] >= picked["first_pick_s"] - 1e-6).all()


def test_combined_realistic_mode_no_deadlock():
    world = _small_world()
    res = _run_small(
        world,
        wave_schedule_h=(6.0, 10.0, 14.0, 18.0),
        zone_picking=True,
        n_zones=2,
        shared_putaway_labor=True,
        replenishment_enabled=True,
        pick_face_capacity_units=25.0,
        replenishment_time_s=60.0,
    )
    assert res.kpis["orders_measured"] > 0
    assert res.kpis["shipped_rate"] > 0.5
    assert res.kpis["replenishment_tasks"] > 0
    assert res.kpis["consolidation_events"] > 0
    assert res.kpis["shared_putaway_hours"] > 0.0


def test_summarise_operations_computes_paired_cis():
    raw = pd.DataFrame(
        [
            {
                "scenario": "baseline_opt",
                "replication": r,
                "on_time_rate": 0.90,
                "distance_per_line_m": 10.0,
                "replenishment_tasks": 0,
                "consolidation_events": 0,
                "shared_putaway_hours": 0.0,
                "putaway_wait_mean_s": 0.0,
            }
            for r in range(3)
        ]
        + [
            {
                "scenario": "planned_waves_4x",
                "replication": r,
                "on_time_rate": 0.88 - 0.01 * r,
                "distance_per_line_m": 9.8,
                "replenishment_tasks": 0,
                "consolidation_events": 0,
                "shared_putaway_hours": 0.0,
                "putaway_wait_mean_s": 0.0,
            }
            for r in range(3)
        ]
    )
    summary = summarise_operations(raw)
    row = summary[summary["scenario"] == "planned_waves_4x"].iloc[0]
    assert row["delta_vs_baseline_opt_on_time"] == pytest.approx(-0.03)
    assert row["ci95_low"] < row["delta_vs_baseline_opt_on_time"] < row["ci95_high"]


def test_operations_study_cli_help():
    proc = subprocess.run(
        [sys.executable, "-m", "src.experiments.operations_study", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "--reps" in proc.stdout
    assert "--workers" in proc.stdout
    assert "--fast" in proc.stdout
