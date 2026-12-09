"""Acceptance tests for Package E (event log and layout export)."""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from config import CONFIG
from src.calibration.fit_parameters import fallback_params
from src.policies.slotting import abc_slotting
from src.replay.contract import validate_events, validate_layout
from src.replay.events import EventLogger, read_events, slice_event_window, write_event_bundle
from src.replay.layout import build_layout
from src.simulation.catalog import build_catalog
from src.simulation.engine import Policies, StochasticStreams, run_simulation
from src.simulation.orders import generate_demand_and_orders
from src.simulation.trucks import build_truck_schedule
from src.simulation.warehouse import build_slots

SMALL_WAREHOUSE = dataclasses.replace(
    CONFIG.warehouse, n_aisles=4, bays_per_aisle=6, levels=2, cold_zone_aisles=(0,)
)
SMALL_CATALOG = dataclasses.replace(CONFIG.catalog, n_skus=60)
SMALL_DEMAND = dataclasses.replace(CONFIG.demand, history_days=60, base_orders_per_day=30.0)
SMALL_SIM = dataclasses.replace(CONFIG.simulation, training_days=6, warmup_days=2, evaluation_days=8)
SMALL_PICKING = dataclasses.replace(CONFIG.picking, n_pickers=2, n_putaway_workers=1)


def _run_pair():
    rng = np.random.default_rng(11)
    calibration = fallback_params()
    slots = build_slots(SMALL_WAREHOUSE)
    catalog = build_catalog(calibration, rng, SMALL_CATALOG, SMALL_DEMAND)
    generated = generate_demand_and_orders(
        catalog, calibration, rng, demand_cfg=SMALL_DEMAND, sim_cfg=SMALL_SIM
    )
    trucks = build_truck_schedule(SMALL_DEMAND.history_days + 3, rng)
    assignment = abc_slotting(catalog, slots, generated.daily_demand)

    kwargs = dict(
        slots=slots,
        catalog=catalog,
        orders=generated.orders,
        order_lines=generated.order_lines,
        receipts=generated.receipts,
        truck_schedule=trucks,
        policies=Policies(
            slot_assignment=assignment,
            dispatch="triage",
            batching="savings",
            routing="nn_2opt",
            loading="triage",
        ),
        window_start_day=generated.window_start_day,
        sim_cfg=SMALL_SIM,
        picking_cfg=SMALL_PICKING,
        warehouse_cfg=SMALL_WAREHOUSE,
    )
    horizon_s = (SMALL_SIM.window_days + 2) * 86400.0
    res_off = run_simulation(
        **kwargs,
        streams=StochasticStreams.build(horizon_s, SMALL_PICKING.n_pickers, 99, SMALL_PICKING),
        event_log=None,
    )
    logger = EventLogger()
    res_on = run_simulation(
        **kwargs,
        streams=StochasticStreams.build(horizon_s, SMALL_PICKING.n_pickers, 99, SMALL_PICKING),
        event_log=logger,
    )
    return res_off, res_on, logger, generated, slots


@pytest.fixture(scope="module")
def logged_run():
    return _run_pair()


def test_logging_leaves_kpis_and_tables_identical(logged_run):
    res_off, res_on, _, _, _ = logged_run
    assert res_on.kpis == res_off.kpis
    pd.testing.assert_frame_equal(res_on.orders, res_off.orders)
    pd.testing.assert_frame_equal(res_on.tours, res_off.tours)
    pd.testing.assert_frame_equal(res_on.trucks, res_off.trucks)
    pd.testing.assert_frame_equal(res_on.putaway, res_off.putaway)


def test_logged_events_and_layout_honour_contract(logged_run, tmp_path):
    _, _, logger, _, slots = logged_run
    layout = build_layout(slots, SMALL_WAREHOUSE, CONFIG.truck)
    assert validate_layout(layout) == []

    events = logger.to_dataframe()
    assert not events.empty
    assert validate_events(events, layout) == []

    paths = write_event_bundle(
        tmp_path,
        events,
        layout,
        run_id="test_small",
        scenario="optimized",
        seed=99,
        window_start_s=0.0,
        window_end_s=float(SMALL_SIM.window_days * 86400.0),
    )
    reloaded = read_events(paths["events"])
    assert validate_events(reloaded, layout) == []


def test_picked_quantities_match_order_lines_for_staged_orders(logged_run):
    _, _, logger, generated, _ = logged_run
    events = logger.to_dataframe()
    staged_ids = set(events.loc[events["type"] == "ORDER_STAGED", "order_id"])
    assert staged_ids

    picks = events[(events["type"] == "TASK_CONFIRMED") & (events["wo_type"] == "PICK")]
    picks_staged = picks[picks["order_id"].isin(staged_ids)]
    picked_qty = picks_staged.groupby(["order_id", "product_id"])["qty"].sum().to_dict()

    lines = generated.order_lines[generated.order_lines["order_id"].isin(staged_ids)]
    expected_qty = lines.groupby(["order_id", "sku_id"])["units"].sum().to_dict()
    assert picked_qty == expected_qty


def test_slice_event_window_remains_contract_valid(logged_run):
    _, _, logger, _, slots = logged_run
    layout = build_layout(slots, SMALL_WAREHOUSE, CONFIG.truck)
    events = logger.to_dataframe()

    start_s = float(SMALL_SIM.measure_start_s)
    end_s = start_s + 2 * 86400.0
    sliced = slice_event_window(events, start_s, end_s)

    assert not sliced.empty
    assert validate_events(sliced, layout) == []
