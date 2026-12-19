"""Tests for Phase 6 bottleneck remediation (load-balanced zones, proactive (s,S) replen) and B2C vs B2B study."""

from __future__ import annotations

import dataclasses
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from config import CONFIG
from src.calibration.fit_parameters import fallback_params
from src.experiments.profile_and_bottleneck_study import run_b2c_vs_b2b_study
from src.policies.slotting import abc_slotting
from src.replay.contract import validate_events
from src.replay.events import EventLogger
from src.replay.layout import build_layout
from src.simulation.catalog import build_catalog
from src.simulation.engine import Policies, StochasticStreams, run_simulation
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
    slot_assignment: pd.DataFrame | None = None,
    event_log: EventLogger | None = None,
    **policy_kw,
):
    slots, catalog, gen, trucks, assign = world
    horizon_s = (SMALL_SIM.window_days + 2) * 86400.0
    policies = Policies(
        slot_assignment=assign if slot_assignment is None else slot_assignment,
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
        event_log=event_log,
        sim_cfg=SMALL_SIM,
        picking_cfg=SMALL_PICKING,
        warehouse_cfg=SMALL_WAREHOUSE,
    )


def test_default_policies_determinism_regression():
    world = _small_world()
    r1 = _run_small(world)
    r2 = _run_small(
        world,
        zone_picking=False,
        zone_strategy="contiguous",
        replenishment_enabled=False,
        proactive_replenishment=False,
        replenishment_threshold_ratio=0.40,
    )
    assert r1.kpis == r2.kpis
    assert r1.kpis["proactive_replenishments"] == 0
    assert r1.kpis["stockout_replenishments"] == 0
    assert r1.kpis["replenishment_tasks"] == 0
    pd.testing.assert_frame_equal(r1.orders, r2.orders)
    pd.testing.assert_frame_equal(r1.tours, r2.tours)
    pd.testing.assert_frame_equal(r1.trucks, r2.trucks)
    pd.testing.assert_frame_equal(r1.putaway, r2.putaway)


def test_zone_strategy_load_balanced_and_validation():
    world = _small_world()
    slots, _, _, _, assign = world

    # Skew scores heavily onto aisles 0 and 1 so contiguous [0,1] vs [2,3] is
    # maximally imbalanced while load_balanced puts 0 & 3 vs 1 & 2 (or similar).
    slot_aisle_map = slots.set_index("slot_id")["aisle"].to_dict()
    skewed_assign = assign.copy()
    aisle_score = {0: 100.0, 1: 80.0, 2: 10.0, 3: 5.0}
    skewed_assign["score"] = skewed_assign["slot_id"].map(
        lambda sid: aisle_score[slot_aisle_map[sid]]
    )

    logger = EventLogger()
    res = _run_small(
        world,
        slot_assignment=skewed_assign,
        zone_picking=True,
        n_zones=2,
        zone_strategy="load_balanced",
        event_log=logger,
    )
    assert res.kpis["orders_measured"] > 0
    assert res.kpis["shipped_rate"] > 0.5

    events = logger.to_dataframe()
    layout = build_layout(slots, SMALL_WAREHOUSE, CONFIG.truck)
    assert validate_events(events, layout) == []

    pick_tasks = events[(events["type"] == "TASK_CONFIRMED") & (events["wo_type"] == "PICK")]
    p0_aisles = {slot_aisle_map[b] for b in pick_tasks.loc[pick_tasks["actor_id"] == "P01", "bin_id"]}
    p1_aisles = {slot_aisle_map[b] for b in pick_tasks.loc[pick_tasks["actor_id"] == "P02", "bin_id"]}
    # Zones must be disjoint and load-balanced (highest-weight aisle 0 must NOT be paired with aisle 1).
    assert p0_aisles.isdisjoint(p1_aisles)
    assert not ({0, 1} <= p0_aisles)
    assert not ({0, 1} <= p1_aisles)

    # Also verify fallback when "score" column is omitted.
    assign_no_score = assign.drop(columns=["score"])
    res_fallback = _run_small(
        world,
        slot_assignment=assign_no_score,
        zone_picking=True,
        n_zones=2,
        zone_strategy="load_balanced",
    )
    assert res_fallback.kpis["orders_measured"] > 0
    assert res_fallback.kpis["shipped_rate"] > 0.5

    # Invalid strategy raises ValueError.
    with pytest.raises(ValueError, match="zone_strategy"):
        _run_small(
            world,
            zone_picking=True,
            n_zones=2,
            zone_strategy="unknown_strategy",
        )


def test_proactive_replenishment_reduces_stockouts_vs_reactive():
    world = _small_world()
    reactive = _run_small(
        world,
        replenishment_enabled=True,
        proactive_replenishment=False,
        pick_face_capacity_units=80.0,
        replenishment_time_s=60.0,
    )
    proactive = _run_small(
        world,
        replenishment_enabled=True,
        proactive_replenishment=True,
        pick_face_capacity_units=80.0,
        replenishment_threshold_ratio=0.45,
        replenishment_time_s=60.0,
    )

    assert reactive.kpis["proactive_replenishments"] == 0
    assert reactive.kpis["stockout_replenishments"] == reactive.kpis["replenishment_tasks"]
    assert reactive.kpis["stockout_replenishments"] > 0

    assert proactive.kpis["proactive_replenishments"] > 0
    assert (
        proactive.kpis["proactive_replenishments"] + proactive.kpis["stockout_replenishments"]
        == proactive.kpis["replenishment_tasks"]
    )
    assert proactive.kpis["stockout_replenishments"] < reactive.kpis["stockout_replenishments"]


def test_b2c_vs_b2b_study_fast_smoke():
    df = run_b2c_vs_b2b_study(n_replications=1, max_workers=1, fast=True)
    expected_cols = {
        "profile",
        "policy",
        "on_time_rate",
        "distance_per_line_m",
        "mean_orders_per_tour",
        "picker_utilisation",
        "delta_on_time_vs_baseline",
        "delta_dist_pct_vs_baseline",
    }
    assert expected_cols.issubset(df.columns)
    assert set(df["profile"]) == {"B2B_wholesale", "B2C_ecommerce"}
    assert set(df["policy"]) == {"baseline", "triage_only", "batch_route_only", "full_optimised"}

    b2b_opt = df[(df["profile"] == "B2B_wholesale") & (df["policy"] == "full_optimised")].iloc[0]
    b2c_opt = df[(df["profile"] == "B2C_ecommerce") & (df["policy"] == "full_optimised")].iloc[0]
    assert b2c_opt["mean_orders_per_tour"] > b2b_opt["mean_orders_per_tour"]


def test_profile_and_bottleneck_study_cli_help():
    proc = subprocess.run(
        [sys.executable, "-m", "src.experiments.profile_and_bottleneck_study", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "--reps" in proc.stdout
    assert "--workers" in proc.stdout
    assert "--fast" in proc.stdout
