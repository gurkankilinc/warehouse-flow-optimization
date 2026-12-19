"""Discrete-event simulation of warehouse operations.

What the engine models, and why each piece earns its place:

* **Pickers** are a limited resource working a fixed shift. Without a capacity
  limit, every order would be picked instantly and deadlines would never bind.
* **Tours** are formed by the dispatch + batching policies and routed by the
  routing policy. This is where the optimisation actually acts.
* **Trucks** arrive early, late or on time, queue for a limited number of dock
  doors, and leave with whatever is staged. An order that misses its truck
  rolls to the next departure and is counted late against its original promise.
* **Putaway** consumes its own small crew and is measured separately, because
  "where do we put incoming goods" is the second half of the problem.

Variance reduction
------------------
Congestion, picker skill and pick-time noise are drawn *before* the run from a
stream that does not depend on the policy under test, and every scenario
replays the same draws. This is the common-random-numbers technique: the
measured difference between two policies is then the effect of the policy
rather than of the weather, which is what makes a five-replication comparison
meaningful instead of noise.

The simulator's own timing formula uses factors (instantaneous congestion,
individual picker skill, residual noise) that are never exposed as model
features, so the pick-time model has irreducible error and cannot simply
re-derive the generator.
"""

from __future__ import annotations

from collections import Counter
import importlib
import math
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd
import simpy

from config import (
    CONFIG,
    PickingConfig,
    PolicyConfig,
    SimulationConfig,
    TruckConfig,
    WarehouseConfig,
)
from src.policies.batching import BATCHING_RULES
from src.policies.dispatch import DISPATCH_RULES
from src.policies.routing import route_nn_2opt, route_s_shape
from src.replay.events import reconstruct_pick_times
from src.replay.layout import RECEIVING_BIN_ID, STAGING_BIN_ID, door_bin_id

__all__ = ["Policies", "SimulationResult", "StochasticStreams", "run_simulation"]

_POLL_S = 60.0          # how often an idle picker checks for work
_RISK_REFRESH_S = 900.0  # WMS recomputes risk scores every 15 minutes
_CONGESTION_BUCKET_S = 900.0

ROUTING_RULES: dict[str, Callable] = {
    "s_shape": route_s_shape,
    "nn_2opt": route_nn_2opt,
}


def _resolve_routing_fn(name: str) -> Callable:
    """Resolve a routing rule from ``ROUTING_RULES`` or ``src.policies.routing``."""
    fn = ROUTING_RULES.get(name)
    if fn is not None:
        return fn
    mod = importlib.import_module("src.policies.routing")
    fn = getattr(mod, f"route_{name}", None)
    if callable(fn):
        return fn
    raise KeyError(name)


class _ZoneOrderView:
    """Per-picker view exposing only remaining lines within the picker's zone."""

    __slots__ = ("_order", "remaining")

    def __init__(self, order: "PendingOrder", remaining: list[int]) -> None:
        self._order = order
        self.remaining = remaining

    def __getattr__(self, name: str):
        return getattr(self._order, name)


# ----------------------------------------------------------------------
# Inputs
# ----------------------------------------------------------------------


@dataclass
class Policies:
    """The decision layer under test."""

    slot_assignment: pd.DataFrame          # sku_id -> slot_id
    dispatch: str = "edd"
    batching: str = "sequential"
    routing: str = "s_shape"
    #: How the crew picks what to load when it cannot load everything.
    #: "fifo" takes staged order; "triage" mirrors the picking-side rule.
    loading: str = "fifo"
    #: Allow idle/available pickers to temporarily assist overloaded dock crews.
    cross_train_loading: bool = False
    pick_time_model: object | None = None  # .predict(DataFrame) -> seconds
    risk_model: object | None = None       # .predict_proba(DataFrame) -> P(miss)
    name: str = "baseline"
    wave_schedule_h: tuple[float, ...] | None = None
    zone_picking: bool = False
    n_zones: int = 2
    zone_strategy: str = "contiguous"
    zone_consolidation_s: float = 45.0
    shared_putaway_labor: bool = False
    replenishment_enabled: bool = False
    proactive_replenishment: bool = False
    replenishment_threshold_ratio: float = 0.40
    pick_face_capacity_units: float = 80.0
    replenishment_time_s: float = 120.0


@dataclass
class StochasticStreams:
    """Pre-drawn randomness, shared identically across scenarios."""

    congestion: np.ndarray      # multiplier per 15-minute bucket
    picker_skill: np.ndarray    # multiplier per picker
    noise: np.ndarray           # residual multiplier per tour

    @classmethod
    def build(
        cls,
        horizon_s: float,
        n_pickers: int,
        seed: int,
        picking_cfg: PickingConfig | None = None,
    ) -> "StochasticStreams":
        picking_cfg = picking_cfg or CONFIG.picking
        rng = np.random.default_rng(seed)

        n_buckets = int(horizon_s / _CONGESTION_BUCKET_S) + 2
        hours = (np.arange(n_buckets) * _CONGESTION_BUCKET_S / 3600.0) % 24.0
        # Aisles are busiest in the middle of the shift, when everyone is out.
        shape = np.sin((hours - 6.0) / 17.0 * np.pi).clip(0.0)
        congestion = picking_cfg.congestion_base + picking_cfg.congestion_amplitude * shape
        congestion *= np.exp(rng.normal(0.0, picking_cfg.congestion_noise_sd, n_buckets))

        picker_skill = np.exp(rng.normal(0.0, picking_cfg.picker_skill_sd, n_pickers))
        noise = np.exp(rng.normal(0.0, picking_cfg.pick_time_noise_cv, 400_000))

        return cls(congestion=congestion, picker_skill=picker_skill, noise=noise)


@dataclass
class PendingOrder:
    idx: int
    order_id: str
    created_s: float
    deadline_s: float            # staging cut-off: when picking must be done
    truck_idx: int               # mutates when the order misses and rolls over
    original_truck_idx: int      # the truck that was promised
    promised_departure_s: float  # that truck's planned departure
    service_level: str
    line_slot: np.ndarray
    line_units: np.ndarray
    line_volume: np.ndarray
    line_level: np.ndarray
    total_lines: int
    line_sku: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=object))
    remaining: list[int] = field(default_factory=list)
    zone_remaining: list[list[int]] = field(default_factory=list)
    predicted_pick_s: float = 0.0
    risk_score: float = 0.0
    first_pick_s: float | None = None
    staged_s: float | None = None
    loaded_s: float | None = None
    shipped_s: float | None = None
    shipped_truck_idx: int = -1
    tours_used: int = 0
    #: "picking" if it was still being picked when its truck loaded,
    #: "loading" if it was ready on the staging lanes but the crew never got to
    #: it. Splitting the blame is the point of modelling loading at all.
    miss_cause: str = ""


@dataclass
class SimulationResult:
    orders: pd.DataFrame
    tours: pd.DataFrame
    trucks: pd.DataFrame
    putaway: pd.DataFrame
    kpis: dict
    risk_snapshots: pd.DataFrame = field(default_factory=pd.DataFrame)
    trace: pd.DataFrame = field(default_factory=pd.DataFrame)


# ----------------------------------------------------------------------
# Engine
# ----------------------------------------------------------------------


def run_simulation(
    *,
    slots: pd.DataFrame,
    catalog: pd.DataFrame,
    orders: pd.DataFrame,
    order_lines: pd.DataFrame,
    receipts: pd.DataFrame,
    truck_schedule: pd.DataFrame,
    policies: Policies,
    streams: StochasticStreams,
    window_start_day: int,
    log_risk_snapshots: bool = False,
    trace_interval_h: float | None = None,
    event_log: object | None = None,
    sim_cfg: SimulationConfig | None = None,
    picking_cfg: PickingConfig | None = None,
    truck_cfg: TruckConfig | None = None,
    policy_cfg: PolicyConfig | None = None,
    warehouse_cfg: WarehouseConfig | None = None,
) -> SimulationResult:
    sim_cfg = sim_cfg or CONFIG.simulation
    picking_cfg = picking_cfg or CONFIG.picking
    truck_cfg = truck_cfg or CONFIG.truck
    policy_cfg = policy_cfg or CONFIG.policy
    warehouse_cfg = warehouse_cfg or CONFIG.warehouse
    cross_aisle_ys = warehouse_cfg.cross_aisle_ys

    origin_h = window_start_day * 24.0
    horizon_s = (sim_cfg.window_days + 2) * 86400.0

    # --- lookup tables -------------------------------------------------
    slot_index = {sid: i for i, sid in enumerate(slots["slot_id"])}
    slot_x = slots["x"].to_numpy()
    slot_y = slots["y"].to_numpy()
    slot_level = slots["level"].to_numpy()
    slot_aisle = slots["aisle"].to_numpy()
    slot_receiving = slots["receiving_distance"].to_numpy()
    slot_ids = slots["slot_id"].to_numpy() if event_log is not None else None
    truck_ids = truck_schedule["truck_id"].to_numpy() if event_log is not None else None

    sku_to_slot = {
        row.sku_id: slot_index[row.slot_id]
        for row in policies.slot_assignment.itertuples(index=False)
    }
    sku_volume = dict(zip(catalog["sku_id"], catalog["volume_l"]))

    dispatch_fn = DISPATCH_RULES[policies.dispatch]
    batching_fn = BATCHING_RULES[policies.batching]
    routing_fn = _resolve_routing_fn(policies.routing)

    effective_n_zones = 1
    slot_zone: np.ndarray | None = None
    if policies.zone_picking:
        if policies.zone_strategy not in ("contiguous", "load_balanced"):
            raise ValueError(
                f"Unknown zone_strategy {policies.zone_strategy!r}; "
                "expected 'contiguous' or 'load_balanced'."
            )
        unique_aisles = np.sort(np.unique(slot_aisle))
        n_aisles = max(int(unique_aisles.size), 1)
        effective_n_zones = max(1, min(int(policies.n_zones), n_aisles))
        aisle_to_zone: dict[int, int] = {}
        if policies.zone_strategy == "contiguous":
            for zid, grp in enumerate(np.array_split(unique_aisles, effective_n_zones)):
                for a in grp:
                    aisle_to_zone[int(a)] = zid
        else:
            aisle_weights: dict[int, float] = {int(a): 0.0 for a in unique_aisles}
            sa = policies.slot_assignment
            use_score = (
                "score" in sa.columns
                and float(pd.to_numeric(sa["score"], errors="coerce").fillna(0.0).clip(lower=0.0).sum()) > 0.0
            )
            dock_distances = (
                slots["dock_distance"].to_numpy(dtype=float)
                if "dock_distance" in slots.columns
                else None
            )
            if use_score:
                for row in sa.itertuples(index=False):
                    s_idx = slot_index[row.slot_id]
                    raw_val = float(row.score)
                    w = max(0.0, raw_val) if math.isfinite(raw_val) else 0.0
                    aisle_weights[int(slot_aisle[s_idx])] += w
            else:
                for row in sa.itertuples(index=False):
                    s_idx = slot_index[row.slot_id]
                    dist_val = float(dock_distances[s_idx]) if dock_distances is not None else 0.0
                    aisle_weights[int(slot_aisle[s_idx])] += 1.0 / (1.0 + max(0.0, dist_val))

            sorted_aisles = sorted(
                (int(a) for a in unique_aisles),
                key=lambda a: (-aisle_weights[a], a),
            )
            zone_weights = [0.0] * effective_n_zones
            for a in sorted_aisles:
                zid = min(range(effective_n_zones), key=lambda z: (zone_weights[z], z))
                aisle_to_zone[a] = zid
                zone_weights[zid] += aisle_weights[a]
        slot_zone = np.array([aisle_to_zone[int(a)] for a in slot_aisle], dtype=int)

    wave_hours = tuple(sorted(policies.wave_schedule_h)) if policies.wave_schedule_h else ()

    def _last_wave_s(now_s: float) -> float:
        day = math.floor(now_s / 86400.0)
        best = (day - 1) * 86400.0 + wave_hours[-1] * 3600.0
        for d in (day - 1, day):
            base = d * 86400.0
            for h in wave_hours:
                t = base + h * 3600.0
                if t <= now_s and t > best:
                    best = t
        return best

    def _next_wave_s(created_s: float) -> float:
        day = math.floor(created_s / 86400.0)
        for d in (day, day + 1):
            base = d * 86400.0
            for h in wave_hours:
                t = base + h * 3600.0
                if t >= created_s:
                    return t
        return created_s

    # --- build order objects -------------------------------------------
    lines_by_order = {
        oid: grp for oid, grp in order_lines.groupby("order_id", sort=False)
    }

    pending_orders: list[PendingOrder] = []
    all_orders: list[PendingOrder] = []
    for i, row in enumerate(orders.itertuples(index=False)):
        grp = lines_by_order.get(row.order_id)
        if grp is None or grp.empty:
            continue
        skus = grp["sku_id"].to_numpy()
        units = grp["units"].to_numpy(dtype=float)
        line_slot = np.array([sku_to_slot[s] for s in skus], dtype=int)
        line_volume = np.array([sku_volume[s] for s in skus], dtype=float) * units

        order = PendingOrder(
            idx=i,
            order_id=row.order_id,
            created_s=(row.created_h - origin_h) * 3600.0,
            deadline_s=(row.deadline_h - origin_h) * 3600.0,
            truck_idx=int(row.truck_idx),
            original_truck_idx=int(row.truck_idx),
            promised_departure_s=(row.truck_departure_h - origin_h) * 3600.0,
            service_level=row.service_level,
            line_slot=line_slot,
            line_units=units,
            line_volume=line_volume,
            line_level=slot_level[line_slot],
            total_lines=len(line_slot),
            line_sku=skus if (event_log is not None or policies.replenishment_enabled) else np.empty(0, dtype=object),
            remaining=list(range(len(line_slot))),
        )
        if slot_zone is not None:
            zr: list[list[int]] = [[] for _ in range(effective_n_zones)]
            for idx_line, s_idx in enumerate(line_slot):
                zr[int(slot_zone[s_idx])].append(idx_line)
            order.zone_remaining = zr
        all_orders.append(order)

    # Predicted pick time is scored for every order in one batched call.
    # Calling the model once per order instead cost tens of seconds per run --
    # the per-call DataFrame construction dominated, not the model itself.
    for order, predicted in zip(
        all_orders,
        _predict_order_pick_times(
            all_orders, policies.pick_time_model, picking_cfg, slot_x, slot_y
        ),
    ):
        order.predicted_pick_s = float(predicted)

    all_orders.sort(key=lambda o: o.created_s)

    # --- trucks ---------------------------------------------------------
    truck_schedule = truck_schedule.copy()
    truck_schedule["departure_s"] = (truck_schedule["planned_departure_h"] - origin_h) * 3600.0
    truck_schedule["arrival_s"] = (truck_schedule["actual_arrival_h"] - origin_h) * 3600.0
    truck_schedule["loading_s"] = truck_schedule["loading_time_h"] * 3600.0

    orders_by_truck: dict[int, list[PendingOrder]] = {}
    for o in all_orders:
        orders_by_truck.setdefault(o.truck_idx, []).append(o)

    # Planned departure by truck index, used when rolling a missed order
    # forward. Simply incrementing the index is not safe: trucks are concurrent
    # processes and a delayed one can depart *after* its successor, so `+1`
    # could hand the order to a truck that has already gone. It would then sit
    # in a list nobody reads again -- occupying a staging slot forever, which
    # eventually fills the lanes and blocks every picker.
    departure_by_idx = truck_schedule["departure_s"].to_numpy()

    # --- simulation state ----------------------------------------------
    env = simpy.Environment()
    docks = simpy.Resource(env, capacity=truck_cfg.n_docks)
    putaway_crew = simpy.Resource(env, capacity=picking_cfg.n_putaway_workers)
    loaders = simpy.Resource(env, capacity=truck_cfg.n_load_teams)
    # A Container rather than a counter: `put` blocks when the lanes are full,
    # so a backed-up dock physically stops pickers from dropping off.
    staging_area = simpy.Container(
        env, capacity=truck_cfg.staging_capacity_orders, init=0
    )

    tour_records: list[dict] = []
    truck_records: list[dict] = []
    putaway_records: list[dict] = []
    risk_snapshots: list[pd.DataFrame] = []
    trace_records: list[dict] = []
    tour_counter = {"n": 0}
    putaway_counter = {"n": 0}
    help_requests: list[dict] = []
    cross_train_records: list[tuple[float, float]] = []
    staged_claimed: set[int] = set()
    consolidation_times: list[float] = []
    pending_putaways: list[tuple[object, float]] = []
    shared_putaway_records: list[tuple[float, float, float]] = []
    forward_stock: dict[str, float] = (
        {sku: float(policies.pick_face_capacity_units) for sku in sku_to_slot}
        if policies.replenishment_enabled
        else {}
    )
    replenishment_times: list[float] = []
    replen_in_flight: set[str] = set()
    proactive_replen_times: list[float] = []
    stockout_replen_times: list[float] = []

    def _bg_replenish(sku_id: str, cap_u: float):
        try:
            with putaway_crew.request() as req:
                yield req
                yield env.timeout(policies.replenishment_time_s)
            forward_stock[sku_id] = forward_stock.get(sku_id, 0.0) + cap_u
            now_t = env.now
            replenishment_times.append(now_t)
            proactive_replen_times.append(now_t)
        finally:
            replen_in_flight.discard(sku_id)
    free_doors = [door_bin_id(i) for i in range(truck_cfg.n_docks)] if event_log is not None else []
    free_loaders = [f"LT{i + 1:02d}" for i in range(truck_cfg.n_load_teams)] if event_log is not None else []
    free_putaway = [f"PA{i + 1:02d}" for i in range(picking_cfg.n_putaway_workers)] if event_log is not None else []
    zone_pending: list[list[PendingOrder]] = (
        [[] for _ in range(effective_n_zones)] if slot_zone is not None else []
    )

    def congestion_at(now_s: float) -> float:
        bucket = min(int(now_s / _CONGESTION_BUCKET_S), streams.congestion.size - 1)
        return float(streams.congestion[bucket])

    # ---------------- tour construction ----------------
    release_horizon_s = policy_cfg.release_horizon_h * 3600.0

    def build_tour(now_s: float, picker_id: int | None = None):
        # Wave release: an order becomes pickable only once its truck is close.
        # Picking further ahead than this fills the staging lanes with work for
        # trucks that have not arrived, and starves the one that has.
        cutoff_created_s = _last_wave_s(now_s) if wave_hours else now_s
        if policies.zone_picking and picker_id is not None and slot_zone is not None:
            picker_zone = picker_id % effective_n_zones
            z_queue = zone_pending[picker_zone]
            ready_views = [
                _ZoneOrderView(o, o.zone_remaining[picker_zone])
                for o in z_queue
                if o.created_s <= cutoff_created_s and o.deadline_s <= now_s + release_horizon_s
            ]
            if not ready_views:
                return None
            ordered = dispatch_fn(ready_views, now_s, policy_cfg)
            raw_tour = batching_fn(ordered, picking_cfg, policy_cfg, slot_aisle)
            if not raw_tour:
                return None
            tour = [(v._order, line_idx) for v, line_idx in raw_tour]
        else:
            ready = [
                o
                for o in pending_orders
                if o.created_s <= cutoff_created_s
                and o.remaining
                and o.deadline_s <= now_s + release_horizon_s
            ]
            if not ready:
                return None
            ordered = dispatch_fn(ready, now_s, policy_cfg)
            tour = batching_fn(ordered, picking_cfg, policy_cfg, slot_aisle)
            if not tour:
                return None
        # Reserve the lines immediately so a second picker cannot claim them.
        for order, line_idx in tour:
            taken = set(line_idx)
            order.remaining = [i for i in order.remaining if i not in taken]
            if policies.zone_picking and picker_id is not None and slot_zone is not None:
                pz = picker_id % effective_n_zones
                rem_z = [i for i in order.zone_remaining[pz] if i not in taken]
                order.zone_remaining[pz] = rem_z
                if not rem_z and order in zone_pending[pz]:
                    zone_pending[pz].remove(order)
            if order.first_pick_s is None:
                order.first_pick_s = now_s
            order.tours_used += 1
        return tour

    def execute_tour(tour, picker_id: int, now_s: float):
        stop_slots = np.concatenate([np.asarray(o.line_slot)[li] for o, li in tour])
        stop_units = np.concatenate([np.asarray(o.line_units)[li] for o, li in tour])
        stop_levels = np.concatenate([np.asarray(o.line_level)[li] for o, li in tour])

        route_order, distance = routing_fn(
            slot_x[stop_slots], slot_y[stop_slots], warehouse_cfg.dock_x, cross_aisle_ys
        )

        congestion = congestion_at(now_s)
        travel_s = distance / picking_cfg.walking_speed_mps * congestion
        handling_s = (
            picking_cfg.per_line_time_s * len(stop_slots)
            + picking_cfg.per_unit_time_s * float(stop_units.sum())
            + picking_cfg.level_penalty_s * float(stop_levels.sum())
        )
        base = picking_cfg.setup_time_s + travel_s + handling_s + picking_cfg.drop_off_time_s

        n = tour_counter["n"]
        tour_counter["n"] = n + 1
        duration = base * streams.picker_skill[picker_id] * streams.noise[n % streams.noise.size]

        record = {
            "tour_id": f"T{n:06d}",
            "picker_id": picker_id,
            "start_s": now_s,
            "hour_of_day": (now_s / 3600.0) % 24.0,
            "day_of_week": int((now_s / 86400.0) % 7),
            "n_orders": len(tour),
            "n_lines": int(len(stop_slots)),
            "total_units": float(stop_units.sum()),
            "total_volume_l": float(
                sum(np.asarray(o.line_volume)[li].sum() for o, li in tour)
            ),
            "n_aisles": int(np.unique(slot_aisle[stop_slots]).size),
            "route_distance_m": float(distance),
            "mean_level": float(stop_levels.mean()),
            "max_level": int(stop_levels.max()),
            "duration_s": float(duration),
        }
        routed_meta = None
        if event_log is not None:
            routed_meta = (
                route_order,
                stop_slots,
                stop_units,
                [o.order_id for o, li in tour for _ in li],
                [str(o.line_sku[i]) for o, li in tour for i in li],
            )
        return duration, record, routed_meta

    def picker_worker(picker_id: int):
        while True:
            wait = _seconds_until_shift(env.now, sim_cfg)
            if wait > 0:
                yield env.timeout(wait)
                continue

            if policies.cross_train_loading and help_requests:
                req = next((r for r in help_requests if r["active"] and not r["claimed"]), None)
                if req is not None:
                    req["claimed"] = True
                    req["helped"] = True
                    h_start = env.now
                    yield req["done"]
                    cross_train_records.append((h_start, env.now))
                    continue

            if policies.shared_putaway_labor and pending_putaways:
                now_s = env.now
                cutoff_created_s = _last_wave_s(now_s) if wave_hours else now_s
                picker_zone = (
                    (picker_id % effective_n_zones)
                    if (policies.zone_picking and slot_zone is not None)
                    else None
                )
                urgent_exists = False
                if picker_zone is None:
                    urgent_exists = any(
                        o.created_s <= cutoff_created_s
                        and o.remaining
                        and o.deadline_s <= now_s + release_horizon_s
                        and (o.deadline_s - now_s) <= 2.5 * 3600.0
                        for o in pending_orders
                    )
                else:
                    urgent_exists = any(
                        o.created_s <= cutoff_created_s
                        and o.deadline_s <= now_s + release_horizon_s
                        and (o.deadline_s - now_s) <= 2.5 * 3600.0
                        for o in zone_pending[picker_zone]
                    )
                if (not urgent_exists) or len(pending_putaways) >= 3:
                    row, arrival_s = pending_putaways.pop(0)
                    slot = sku_to_slot[row.sku_id]
                    distance = 2.0 * float(slot_receiving[slot])
                    pa_start = env.now
                    pa_duration = (
                        picking_cfg.setup_time_s
                        + distance / picking_cfg.walking_speed_mps * congestion_at(pa_start)
                        + picking_cfg.per_unit_time_s * float(row.units)
                    )
                    yield env.timeout(pa_duration)
                    pa_end = env.now
                    putaway_records.append(
                        {
                            "receipt_id": row.receipt_id,
                            "sku_id": row.sku_id,
                            "units": int(row.units),
                            "arrival_s": arrival_s,
                            "completed_s": pa_end,
                            "distance_m": distance,
                            "duration_s": pa_duration,
                        }
                    )
                    shared_putaway_records.append((pa_start, pa_duration, pa_start - arrival_s))
                    if event_log is not None:
                        pa_n = putaway_counter["n"] + 1
                        putaway_counter["n"] = pa_n
                        pa_wo = f"PA{pa_n:06d}"
                        picker_str = f"P{picker_id + 1:02d}"
                        dst_bin = str(slot_ids[slot])
                        t_task = pa_start + 0.5 * (pa_end - pa_start)
                        event_log.emit(
                            pa_start,
                            "WO_STARTED",
                            actor_kind="PICKER",
                            actor_id=picker_str,
                            inbound_id=row.receipt_id,
                            wo_id=pa_wo,
                            wo_type="PUTAWAY",
                            extra={
                                "stops": [dst_bin],
                                "distance_m": round(distance, 3),
                                "duration_s": round(pa_duration, 3),
                            },
                        )
                        event_log.emit(
                            t_task,
                            "TASK_CONFIRMED",
                            actor_kind="PICKER",
                            actor_id=picker_str,
                            inbound_id=row.receipt_id,
                            wo_id=pa_wo,
                            wt_id=f"{pa_wo}-001",
                            wo_type="PUTAWAY",
                            bin_id=RECEIVING_BIN_ID,
                            dst_bin_id=dst_bin,
                            product_id=row.sku_id,
                            qty=int(row.units),
                            derived=True,
                        )
                        event_log.emit(
                            pa_end,
                            "WO_FINISHED",
                            actor_kind="PICKER",
                            actor_id=picker_str,
                            inbound_id=row.receipt_id,
                            wo_id=pa_wo,
                            wo_type="PUTAWAY",
                        )
                    continue

            tour = build_tour(env.now, picker_id=picker_id)
            if tour is None:
                yield env.timeout(_POLL_S)
                continue

            duration, record, routed_meta = execute_tour(tour, picker_id, env.now)
            yield env.timeout(duration)

            record["end_s"] = env.now
            tour_records.append(record)

            if event_log is not None and routed_meta is not None:
                route_order, stop_slots, stop_units, stop_orders, stop_skus = routed_meta
                wo_id = record["tour_id"]
                picker_str = f"P{picker_id + 1:02d}"
                start_s = float(record["start_s"])
                end_s = float(record["end_s"])
                routed_slots = stop_slots[route_order]
                routed_bins = [str(slot_ids[s]) for s in routed_slots]
                event_log.emit(
                    start_s,
                    "WO_STARTED",
                    actor_kind="PICKER",
                    actor_id=picker_str,
                    wo_id=wo_id,
                    wo_type="PICK",
                    extra={
                        "stops": routed_bins,
                        "orders": [o.order_id for o, _ in tour],
                        "distance_m": round(float(record["route_distance_m"]), 3),
                        "duration_s": round(float(duration), 3),
                    },
                )
                task_times = reconstruct_pick_times(
                    start_s,
                    duration,
                    slot_x[routed_slots],
                    slot_y[routed_slots],
                    dock_x=warehouse_cfg.dock_x,
                    cross_aisle_ys=cross_aisle_ys,
                    walking_speed_mps=picking_cfg.walking_speed_mps,
                    per_line_time_s=picking_cfg.per_line_time_s,
                )
                for task_n, (t_task, r_idx) in enumerate(zip(task_times, route_order), start=1):
                    t_clamped = min(max(float(t_task), start_s), end_s)
                    event_log.emit(
                        t_clamped,
                        "TASK_CONFIRMED",
                        actor_kind="PICKER",
                        actor_id=picker_str,
                        order_id=stop_orders[r_idx],
                        wo_id=wo_id,
                        wt_id=f"{wo_id}-{task_n:03d}",
                        wo_type="PICK",
                        bin_id=str(slot_ids[stop_slots[r_idx]]),
                        dst_bin_id=STAGING_BIN_ID,
                        product_id=stop_skus[r_idx],
                        qty=int(round(stop_units[r_idx])),
                        derived=True,
                    )
                event_log.emit(
                    end_s,
                    "WO_FINISHED",
                    actor_kind="PICKER",
                    actor_id=picker_str,
                    wo_id=wo_id,
                    wo_type="PICK",
                )

            if policies.replenishment_enabled:
                cap_units = max(float(policies.pick_face_capacity_units), 1.0)
                if not policies.proactive_replenishment:
                    replen_needed = 0
                    for order, line_idx in tour:
                        for idx in line_idx:
                            sku = str(order.line_sku[idx])
                            units = float(order.line_units[idx])
                            forward_stock[sku] = forward_stock.get(sku, cap_units) - units
                            while forward_stock[sku] < 0.0:
                                forward_stock[sku] += cap_units
                                replen_needed += 1
                                replenishment_times.append(env.now)
                                stockout_replen_times.append(env.now)
                    if replen_needed > 0:
                        if policies.shared_putaway_labor:
                            yield env.timeout(replen_needed * policies.replenishment_time_s)
                        else:
                            for _ in range(replen_needed):
                                with putaway_crew.request() as req:
                                    yield req
                                    yield env.timeout(policies.replenishment_time_s)
                else:
                    threshold_units = float(policies.replenishment_threshold_ratio) * cap_units
                    consumed_by_sku: dict[str, float] = {}
                    for order, line_idx in tour:
                        for idx in line_idx:
                            sku = str(order.line_sku[idx])
                            consumed_by_sku[sku] = (
                                consumed_by_sku.get(sku, 0.0) + float(order.line_units[idx])
                            )

                    emergency_needed = 0
                    for sku, units in consumed_by_sku.items():
                        forward_stock[sku] = forward_stock.get(sku, cap_units) - units
                        while forward_stock[sku] < 0.0:
                            forward_stock[sku] += cap_units
                            emergency_needed += 1
                            replenishment_times.append(env.now)
                            stockout_replen_times.append(env.now)

                    if emergency_needed > 0:
                        if policies.shared_putaway_labor:
                            yield env.timeout(emergency_needed * policies.replenishment_time_s)
                        else:
                            for _ in range(emergency_needed):
                                with putaway_crew.request() as req:
                                    yield req
                                    yield env.timeout(policies.replenishment_time_s)

                    for sku in consumed_by_sku:
                        if forward_stock[sku] <= threshold_units and sku not in replen_in_flight:
                            replen_in_flight.add(sku)
                            env.process(_bg_replenish(sku, cap_units))

            for order, _ in tour:
                if order.remaining or order.staged_s is not None:
                    continue
                if policies.zone_picking:
                    if order.idx in staged_claimed:
                        continue
                    staged_claimed.add(order.idx)
                    if order.tours_used > 1:
                        consolidation_times.append(env.now)
                        if policies.zone_consolidation_s > 0:
                            yield env.timeout(policies.zone_consolidation_s)
                # Dropping off needs room on the staging lanes. When the dock
                # has backed up there is none, and the picker waits -- the
                # loading operation reaching back and stalling picking.
                yield staging_area.put(1)
                order.staged_s = env.now
                if event_log is not None:
                    event_log.emit(
                        env.now,
                        "ORDER_STAGED",
                        actor_kind="ORDER",
                        actor_id=order.order_id,
                        order_id=order.order_id,
                        bin_id=STAGING_BIN_ID,
                    )
                if order in pending_orders:
                    pending_orders.remove(order)

    def order_arrivals():
        for order in all_orders:
            delay = order.created_s - env.now
            if delay > 0:
                yield env.timeout(delay)
            pending_orders.append(order)
            if slot_zone is not None:
                for zid, z_lines in enumerate(order.zone_remaining):
                    if z_lines:
                        zone_pending[zid].append(order)
            if event_log is not None:
                event_log.emit(
                    order.created_s,
                    "ORDER_CREATED",
                    actor_kind="ORDER",
                    actor_id=order.order_id,
                    order_id=order.order_id,
                    tu_id=str(truck_ids[order.original_truck_idx]),
                )
                eff_created = _next_wave_s(order.created_s) if wave_hours else order.created_s
                release_s = max(eff_created, order.deadline_s - release_horizon_s)
                if release_s <= horizon_s:
                    event_log.emit(
                        release_s,
                        "ORDER_RELEASED",
                        actor_kind="ORDER",
                        actor_id=order.order_id,
                        order_id=order.order_id,
                        derived=True,
                    )

    def risk_refresh():
        """Periodically rescore pending orders, the way a WMS would.

        When ``log_risk_snapshots`` is on, every scoring pass is also recorded.
        Those snapshots -- features as they looked at a decision moment, joined
        later to whether the order actually missed its truck -- are the training
        set for the SLA risk model. Building the training data this way is the
        only honest option: the label only exists once the run has played out.
        """
        while True:
            yield env.timeout(_RISK_REFRESH_S)
            if not pending_orders:
                continue

            need_features = log_risk_snapshots or policies.risk_model is not None
            if not need_features:
                continue

            snapshot = list(pending_orders)
            features = _risk_features(
                snapshot,
                env.now,
                picking_cfg,
                staging_level=staging_area.level,
                staging_capacity=truck_cfg.staging_capacity_orders,
            )

            if log_risk_snapshots:
                logged = features.copy()
                logged["order_id"] = [o.order_id for o in snapshot]
                logged["snapshot_s"] = env.now
                risk_snapshots.append(logged)

            if policies.risk_model is None:
                continue
            try:
                scores = policies.risk_model.predict_proba(features)
            except Exception:  # noqa: BLE001 - a broken model must not kill the run
                continue
            for order, score in zip(snapshot, scores):
                order.risk_score = float(score)

    def truck_process(row):
        arrival = float(row.arrival_s)
        if arrival > 0:
            yield env.timeout(arrival)
        if event_log is not None:
            event_log.emit(
                arrival,
                "TU_ARRIVED",
                actor_kind="TU",
                actor_id=row.truck_id,
                tu_id=row.truck_id,
            )

        # Wait in the yard until it is nearly time to load.
        load_start_target = float(row.departure_s) - float(row.loading_s)
        if env.now < load_start_target:
            yield env.timeout(load_start_target - env.now)

        queue_entry = env.now
        with docks.request() as dock_req:
            yield dock_req
            dock_wait = env.now - queue_entry
            door_id = free_doors.pop(0) if event_log is not None else None
            try:
                if event_log is not None:
                    event_log.emit(
                        env.now,
                        "TU_DOCKED",
                        actor_kind="TU",
                        actor_id=row.truck_id,
                        tu_id=row.truck_id,
                        bin_id=door_id,
                    )

                with loaders.request() as crew:
                    yield crew
                    crew_wait = env.now - queue_entry - dock_wait
                    lt_id = free_loaders.pop(0) if event_log is not None else None
                    try:
                        if event_log is not None:
                            event_log.emit(
                                env.now,
                                "LOADING_STARTED",
                                actor_kind="LOAD_TEAM",
                                actor_id=lt_id,
                                tu_id=row.truck_id,
                            )
                        # Everything on the staging lanes at this moment is loadable;
                        # anything still being picked has already missed this truck.
                        cutoff = env.now

                        assigned = orders_by_truck.get(int(row.Index), [])
                        loadable = [
                            o for o in assigned
                            if o.shipped_s is None
                            and o.staged_s is not None
                            and o.staged_s <= cutoff
                        ]
                        ready = _order_for_loading(loadable, policies.loading, truck_cfg)

                        # The crew has until departure, and never less than a minimum
                        # turn -- a truck that arrived late still gets loaded, it just
                        # leaves late.
                        window = max(
                            float(row.departure_s) - env.now,
                            truck_cfg.min_loading_window_h * 3600.0,
                        )
                        spent, loaded = 0.0, []
                        if not policies.cross_train_loading:
                            for order in ready:
                                cost = _loading_cost(order, truck_cfg)
                                if spent + cost > window or len(loaded) >= int(row.capacity_orders):
                                    break
                                spent += cost
                                loaded.append(order)
                            yield env.timeout(spent)
                        else:
                            cap = int(row.capacity_orders)
                            total_cost = sum(_loading_cost(o, truck_cfg) for o in ready[:cap])
                            help_req = None
                            if total_cost > window:
                                help_req = {
                                    "active": True,
                                    "claimed": False,
                                    "helped": False,
                                    "done": env.event(),
                                }
                                help_requests.append(help_req)
                            try:
                                for order in ready:
                                    if len(loaded) >= cap:
                                        break
                                    speedup = (
                                        policy_cfg.cross_train_speedup
                                        if (help_req is not None and help_req["helped"])
                                        else 1.0
                                    )
                                    cost = _loading_cost(order, truck_cfg) / speedup
                                    if spent + cost > window:
                                        break
                                    yield env.timeout(cost)
                                    spent += cost
                                    loaded.append(order)
                            finally:
                                if help_req is not None:
                                    help_req["active"] = False
                                    if help_req in help_requests:
                                        help_requests.remove(help_req)
                                    if not help_req["done"].triggered:
                                        help_req["done"].succeed()

                        if loaded:
                            yield staging_area.get(len(loaded))
                        for order in loaded:
                            order.loaded_s = env.now
                            if event_log is not None:
                                event_log.emit(
                                    env.now,
                                    "ORDER_LOADED",
                                    actor_kind="LOAD_TEAM",
                                    actor_id=lt_id,
                                    order_id=order.order_id,
                                    tu_id=row.truck_id,
                                )
                    finally:
                        if lt_id is not None:
                            free_loaders.append(lt_id)
            finally:
                if door_id is not None:
                    free_doors.append(door_id)

        departure = max(env.now, float(row.departure_s))
        if env.now < departure:
            yield env.timeout(departure - env.now)

        if event_log is not None:
            event_log.emit(
                departure,
                "TU_DEPARTED",
                actor_kind="TU",
                actor_id=row.truck_id,
                tu_id=row.truck_id,
            )

        for order in loaded:
            order.shipped_s = departure
            order.shipped_truck_idx = int(row.Index)
            if event_log is not None:
                event_log.emit(
                    departure,
                    "ORDER_SHIPPED",
                    actor_kind="ORDER",
                    actor_id=order.order_id,
                    order_id=order.order_id,
                    tu_id=row.truck_id,
                )

        rolled_picking = rolled_loading = 0
        for order in assigned:
            if order.shipped_s is not None:
                continue
            # Attribute the miss. `miss_cause` keeps the *first* reason, since
            # an order that rolls twice was really lost at the first hurdle.
            if order.staged_s is not None and order.staged_s <= cutoff:
                rolled_loading += 1
                cause_upper = "LOADING"
                if not order.miss_cause:
                    order.miss_cause = "loading"
            else:
                rolled_picking += 1
                cause_upper = "PICKING"
                if not order.miss_cause:
                    order.miss_cause = "picking"

            # Roll to the next truck that has not left yet, never merely to the
            # next index.
            nxt = int(np.searchsorted(departure_by_idx, env.now, side="right"))
            target = max(order.truck_idx + 1, nxt)
            new_tu = str(truck_ids[target]) if (event_log is not None and target < departure_by_idx.size) else None
            if target < departure_by_idx.size:
                order.truck_idx = target
                orders_by_truck.setdefault(target, []).append(order)
            if event_log is not None:
                event_log.emit(
                    departure,
                    "ORDER_MISSED",
                    actor_kind="ORDER",
                    actor_id=order.order_id,
                    order_id=order.order_id,
                    tu_id=row.truck_id,
                    extra={"cause": cause_upper, "new_tu_id": new_tu},
                )

        truck_records.append(
            {
                "truck_idx": int(row.Index),
                "truck_id": row.truck_id,
                "planned_departure_s": float(row.departure_s),
                "arrival_s": arrival,
                "delay_h": float(row.delay_h),
                "dock_wait_s": dock_wait,
                "crew_wait_s": crew_wait,
                "loading_time_s": spent,
                "loading_window_s": window,
                "window_used_pct": 100.0 * spent / max(window, 1e-9),
                "departure_s": departure,
                "orders_ready": len(ready),
                "orders_loaded": len(loaded),
                "orders_rolled": rolled_picking + rolled_loading,
                "rolled_picking": rolled_picking,
                "rolled_loading": rolled_loading,
            }
        )

    def putaway_arrivals():
        for row in receipts.itertuples(index=False):
            arrival_s = (row.arrival_h - origin_h) * 3600.0
            delay = arrival_s - env.now
            if delay > 0:
                yield env.timeout(delay)
            if policies.shared_putaway_labor:
                pending_putaways.append((row, arrival_s))
            else:
                env.process(putaway_task(row, arrival_s))

    def putaway_task(row, arrival_s: float):
        with putaway_crew.request() as req:
            yield req
            pa_id = free_putaway.pop(0) if event_log is not None else None
            try:
                slot = sku_to_slot[row.sku_id]
                distance = 2.0 * float(slot_receiving[slot])
                duration = (
                    picking_cfg.setup_time_s
                    + distance / picking_cfg.walking_speed_mps * congestion_at(env.now)
                    + picking_cfg.per_unit_time_s * float(row.units)
                )
                pa_start = env.now
                yield env.timeout(duration)
                pa_end = env.now
                putaway_records.append(
                    {
                        "receipt_id": row.receipt_id,
                        "sku_id": row.sku_id,
                        "units": int(row.units),
                        "arrival_s": arrival_s,
                        "completed_s": pa_end,
                        "distance_m": distance,
                        "duration_s": duration,
                    }
                )
                if event_log is not None:
                    pa_n = putaway_counter["n"] + 1
                    putaway_counter["n"] = pa_n
                    pa_wo = f"PA{pa_n:06d}"
                    dst_bin = str(slot_ids[slot])
                    t_task = pa_start + 0.5 * (pa_end - pa_start)
                    event_log.emit(
                        pa_start,
                        "WO_STARTED",
                        actor_kind="PUTAWAY",
                        actor_id=pa_id,
                        inbound_id=row.receipt_id,
                        wo_id=pa_wo,
                        wo_type="PUTAWAY",
                        extra={
                            "stops": [dst_bin],
                            "distance_m": round(distance, 3),
                            "duration_s": round(duration, 3),
                        },
                    )
                    event_log.emit(
                        t_task,
                        "TASK_CONFIRMED",
                        actor_kind="PUTAWAY",
                        actor_id=pa_id,
                        inbound_id=row.receipt_id,
                        wo_id=pa_wo,
                        wt_id=f"{pa_wo}-001",
                        wo_type="PUTAWAY",
                        bin_id=RECEIVING_BIN_ID,
                        dst_bin_id=dst_bin,
                        product_id=row.sku_id,
                        qty=int(row.units),
                        derived=True,
                    )
                    event_log.emit(
                        pa_end,
                        "WO_FINISHED",
                        actor_kind="PUTAWAY",
                        actor_id=pa_id,
                        inbound_id=row.receipt_id,
                        wo_id=pa_wo,
                        wo_type="PUTAWAY",
                    )
            finally:
                if pa_id is not None:
                    free_putaway.append(pa_id)

    def trace():
        """Periodic snapshot of the whole system.

        A discrete-event model that quietly stops doing work looks identical to
        one that finished early, so being able to watch the queues is not a
        debugging luxury -- it is the only way to tell the two apart.
        """
        while True:
            yield env.timeout(trace_interval_h * 3600.0)
            cutoff_created_s = _last_wave_s(env.now) if wave_hours else env.now
            releasable = sum(
                1
                for o in pending_orders
                if o.created_s <= cutoff_created_s and o.deadline_s <= env.now + release_horizon_s
            )
            trace_records.append(
                {
                    "day": env.now / 86400.0,
                    "pending": len(pending_orders),
                    "releasable": releasable,
                    "staging_level": staging_area.level,
                    "staging_put_queue": len(staging_area.put_queue),
                    "staging_get_queue": len(staging_area.get_queue),
                    "dock_queue": len(docks.queue),
                    "loader_queue": len(loaders.queue),
                    "tours": len(tour_records),
                }
            )

    # --- wire up and run -------------------------------------------------
    if trace_interval_h:
        env.process(trace())
    env.process(order_arrivals())
    env.process(putaway_arrivals())
    env.process(risk_refresh())
    for pid in range(picking_cfg.n_pickers):
        env.process(picker_worker(pid))

    window_trucks = truck_schedule[
        (truck_schedule["departure_s"] >= -86400) & (truck_schedule["departure_s"] <= horizon_s)
    ]
    for row in window_trucks.itertuples():
        env.process(truck_process(row))

    env.run(until=horizon_s)

    snapshots = (
        pd.concat(risk_snapshots, ignore_index=True) if risk_snapshots else pd.DataFrame()
    )
    result = _collect_results(
        all_orders, tour_records, truck_records, putaway_records, snapshots,
        sim_cfg, picking_cfg, truck_cfg,
        cross_train_records=cross_train_records if policies.cross_train_loading else None,
        replenishment_times=replenishment_times,
        proactive_replen_times=proactive_replen_times,
        stockout_replen_times=stockout_replen_times,
        consolidation_times=consolidation_times,
        shared_putaway_records=shared_putaway_records,
    )
    result.trace = pd.DataFrame(trace_records)
    return result


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------


def _loading_cost(order: PendingOrder, truck_cfg: TruckConfig) -> float:
    return (
        truck_cfg.load_setup_per_order_s
        + truck_cfg.load_per_unit_s * float(order.line_units.sum())
    )


def _order_for_loading(
    loadable: list[PendingOrder], rule: str, truck_cfg: TruckConfig
) -> list[PendingOrder]:
    """Decide what goes on the deck first when it cannot all fit.

    ``fifo`` -- whatever reached the staging lanes first. The natural default,
    and what happens when nobody has thought about it.

    ``triage`` -- the loading-side mirror of the picking-side rule, and it falls
    out of how the KPI is defined. An order that has *already* missed a truck
    cannot become on-time again, because on-time means leaving on the truck it
    was promised; loading it can no longer move that number. An order that has
    not missed yet still can. So the crew loads the not-yet-missed orders first,
    and within those the cheapest to handle, since fitting more of them into the
    same window saves more deadlines.
    """
    if rule == "triage":
        return sorted(
            loadable,
            key=lambda o: (
                1 if o.miss_cause else 0,          # rescuable first
                _loading_cost(o, truck_cfg),       # then quickest to load
            ),
        )
    return sorted(loadable, key=lambda o: o.staged_s)


def _seconds_until_shift(now_s: float, sim_cfg: SimulationConfig) -> float:
    """0 if the shift is running, otherwise the wait until it starts."""
    day = math.floor(now_s / 86400.0)
    start = day * 86400.0 + sim_cfg.shift_start_hour * 3600.0
    end = day * 86400.0 + sim_cfg.shift_end_hour * 3600.0
    if now_s < start:
        return start - now_s
    if now_s < end:
        return 0.0
    return (day + 1) * 86400.0 + sim_cfg.shift_start_hour * 3600.0 - now_s


def _predict_order_pick_times(
    orders: list[PendingOrder],
    model,
    picking_cfg: PickingConfig,
    slot_x: np.ndarray,
    slot_y: np.ndarray,
) -> np.ndarray:
    """Estimate how long each order will take, for slack computation.

    Without a model this is the analytic estimate a planner would make by hand:
    handling time plus a rough allowance for walking. That is the honest
    baseline the ML estimator has to beat.

    Note the features describe the *order*, not the tour it eventually rides
    in: at the moment slack is computed, nobody knows what it will be batched
    with. Estimating from what is actually known is the point.
    """
    if not orders:
        return np.zeros(0)

    n_lines = np.array([o.total_lines for o in orders], dtype=float)
    units = np.array([float(o.line_units.sum()) for o in orders])
    handling = picking_cfg.per_line_time_s * n_lines + picking_cfg.per_unit_time_s * units
    fixed = picking_cfg.setup_time_s + picking_cfg.drop_off_time_s

    if model is None:
        rough_travel = np.array(
            [
                2.0 * float(np.mean(slot_y[o.line_slot])) + float(np.ptp(slot_x[o.line_slot]))
                for o in orders
            ]
        )
        return fixed + handling + rough_travel / picking_cfg.walking_speed_mps

    features = pd.DataFrame(
        {
            "n_lines": n_lines,
            "total_units": units,
            "total_volume_l": [float(o.line_volume.sum()) for o in orders],
            "n_aisles": [int(np.unique(slot_x[o.line_slot]).size) for o in orders],
            "mean_level": [float(o.line_level.mean()) for o in orders],
            "max_level": [int(o.line_level.max()) for o in orders],
            "hour_of_day": [(o.created_s / 3600.0) % 24.0 for o in orders],
            "day_of_week": [int((o.created_s / 86400.0) % 7) for o in orders],
            "n_orders": 1,
            "route_distance_m": rough_route_distance(orders, slot_x, slot_y),
        }
    )
    try:
        return np.asarray(model.predict(features)).ravel()
    except Exception:  # noqa: BLE001 - fall back rather than abort the run
        return fixed + handling


def rough_route_distance(
    orders: list[PendingOrder], slot_x: np.ndarray, slot_y: np.ndarray
) -> np.ndarray:
    """Cheap stand-in for the tour distance the model was trained on.

    The real route is unknown before batching, so this uses the span of the
    order's own stops. It is an approximation, and the pick-time model is
    correspondingly less accurate here than on the tours it was fitted to --
    a limitation worth naming rather than hiding.
    """
    return np.array(
        [
            2.0 * float(np.mean(slot_y[o.line_slot])) + float(np.ptp(slot_x[o.line_slot]))
            for o in orders
        ]
    )


def _risk_features(
    pending: list[PendingOrder],
    now_s: float,
    picking_cfg: PickingConfig,
    *,
    staging_level: int = 0,
    staging_capacity: int = 300,
) -> pd.DataFrame:
    lines_rem = np.array([len(o.remaining) for o in pending], dtype=float)
    queue_lines = float(lines_rem.sum())
    deadlines = np.array([o.deadline_s for o in pending], dtype=float)
    order_idx = np.argsort(deadlines, kind="stable")
    sorted_dl = deadlines[order_idx]
    cum_lines = np.cumsum(lines_rem[order_idx])
    right_pos = np.searchsorted(sorted_dl, deadlines, side="right") - 1
    urgent_lines_ahead = cum_lines[right_pos]
    truck_counts = Counter(o.truck_idx for o in pending)

    return pd.DataFrame(
        {
            "slack_s": [o.deadline_s - now_s - o.predicted_pick_s for o in pending],
            "predicted_pick_s": [o.predicted_pick_s for o in pending],
            "lines_remaining": [len(o.remaining) for o in pending],
            "total_lines": [o.total_lines for o in pending],
            "age_s": [now_s - o.created_s for o in pending],
            "queue_orders": len(pending),
            "queue_lines": queue_lines,
            "hour_of_day": (now_s / 3600.0) % 24.0,
            "day_of_week": int((now_s / 86400.0) % 7),
            "staging_level": float(staging_level),
            "staging_fill_ratio": float(staging_level) / max(float(staging_capacity), 1.0),
            "urgent_lines_ahead": urgent_lines_ahead,
            "orders_same_truck": [truck_counts[o.truck_idx] for o in pending],
        }
    )


def _collect_results(
    all_orders: list[PendingOrder],
    tour_records: list[dict],
    truck_records: list[dict],
    putaway_records: list[dict],
    risk_snapshots: pd.DataFrame,
    sim_cfg: SimulationConfig,
    picking_cfg: PickingConfig,
    truck_cfg: TruckConfig,
    cross_train_records: list[tuple[float, float]] | None = None,
    replenishment_times: list[float] | None = None,
    proactive_replen_times: list[float] | None = None,
    stockout_replen_times: list[float] | None = None,
    consolidation_times: list[float] | None = None,
    shared_putaway_records: list[tuple[float, float, float]] | None = None,
) -> SimulationResult:
    orders_df = pd.DataFrame(
        [
            {
                "order_id": o.order_id,
                "service_level": o.service_level,
                "created_s": o.created_s,
                "deadline_s": o.deadline_s,
                "promised_departure_s": o.promised_departure_s,
                "first_pick_s": o.first_pick_s,
                "staged_s": o.staged_s,
                "loaded_s": o.loaded_s,
                "shipped_s": o.shipped_s,
                "miss_cause": o.miss_cause,
                "total_lines": o.total_lines,
                "tours_used": o.tours_used,
                "predicted_pick_s": o.predicted_pick_s,
                "original_truck_idx": o.original_truck_idx,
                "shipped_truck_idx": o.shipped_truck_idx,
            }
            for o in all_orders
        ]
    )

    orders_df["in_measurement_window"] = orders_df["created_s"].between(
        sim_cfg.measure_start_s, sim_cfg.measure_end_s
    )
    orders_df["in_training_window"] = orders_df["created_s"] < sim_cfg.training_end_s

    # Two different questions, kept deliberately separate:
    #
    #   on_time      did the order leave on the truck it was promised? This is
    #                the warehouse's own KPI -- the part pickers control.
    #   tardiness_h  how late was it against the promised departure *clock*?
    #                This includes the carrier's own lateness, which the
    #                warehouse cannot control.
    #
    # An order can therefore be on time and still carry tardiness, because it
    # caught the right truck and that truck left the yard late. Collapsing the
    # two would either blame the warehouse for carrier delays or hide them.
    #
    # Note the staging deadline (`deadline_s`) is the operational target that
    # makes the promise achievable, not the promise itself: every truck departs
    # after its own staging cut-off, so scoring ship time against the staging
    # deadline would mark literally every order late.
    orders_df["shipped"] = orders_df["shipped_s"].notna()
    orders_df["on_time"] = orders_df["shipped"] & (
        orders_df["shipped_truck_idx"] == orders_df["original_truck_idx"]
    )
    # Secondary view: did the picking operation itself hit the staging target?
    orders_df["staged_on_time"] = orders_df["staged_s"].notna() & (
        orders_df["staged_s"] <= orders_df["deadline_s"] + 1e-6
    )
    orders_df["tardiness_h"] = (
        (orders_df["shipped_s"] - orders_df["promised_departure_s"]).clip(lower=0.0) / 3600.0
    )
    # How long an order sat on the staging lanes waiting for a loader. This is
    # dead time the picking side cannot see and the loading side owns.
    orders_df["staging_dwell_h"] = (
        (orders_df["loaded_s"] - orders_df["staged_s"]) / 3600.0
    )

    tours_df = pd.DataFrame(tour_records)
    trucks_df = pd.DataFrame(truck_records)
    putaway_df = pd.DataFrame(putaway_records)

    kpis = _compute_kpis(
        orders_df, tours_df, trucks_df, putaway_df, sim_cfg, picking_cfg, truck_cfg,
        cross_train_records=cross_train_records,
        replenishment_times=replenishment_times,
        proactive_replen_times=proactive_replen_times,
        stockout_replen_times=stockout_replen_times,
        consolidation_times=consolidation_times,
        shared_putaway_records=shared_putaway_records,
    )
    return SimulationResult(
        orders_df, tours_df, trucks_df, putaway_df, kpis, risk_snapshots
    )


def _compute_kpis(
    orders_df: pd.DataFrame,
    tours_df: pd.DataFrame,
    trucks_df: pd.DataFrame,
    putaway_df: pd.DataFrame,
    sim_cfg: SimulationConfig,
    picking_cfg: PickingConfig,
    truck_cfg: TruckConfig,
    cross_train_records: list[tuple[float, float]] | None = None,
    replenishment_times: list[float] | None = None,
    proactive_replen_times: list[float] | None = None,
    stockout_replen_times: list[float] | None = None,
    consolidation_times: list[float] | None = None,
    shared_putaway_records: list[tuple[float, float, float]] | None = None,
) -> dict:
    m = orders_df[orders_df["in_measurement_window"]]
    warmup_s = sim_cfg.measure_start_s
    end_s = sim_cfg.measure_end_s

    kpis: dict[str, float] = {
        "orders_measured": int(len(m)),
        "on_time_rate": float(m["on_time"].mean()) if len(m) else float("nan"),
        "staged_on_time_rate": float(m["staged_on_time"].mean()) if len(m) else float("nan"),
        "shipped_rate": float(m["shipped"].mean()) if len(m) else float("nan"),
        "mean_tardiness_h": float(m.loc[m["shipped"], "tardiness_h"].mean()) if len(m) else float("nan"),
        "p95_tardiness_h": float(m.loc[m["shipped"], "tardiness_h"].quantile(0.95)) if len(m) else float("nan"),
        # Splitting total lateness by cause: an order that caught its truck is
        # only late because the carrier was, and no picking policy can fix that.
        "mean_tardiness_h__made_truck": (
            float(m.loc[m["on_time"], "tardiness_h"].mean()) if m["on_time"].any() else 0.0
        ),
        "mean_tardiness_h__missed_truck": (
            float(m.loc[m["shipped"] & ~m["on_time"], "tardiness_h"].mean())
            if (m["shipped"] & ~m["on_time"]).any()
            else 0.0
        ),
    }

    for level, grp in m.groupby("service_level"):
        kpis[f"on_time_rate__{level}"] = float(grp["on_time"].mean())

    if not tours_df.empty:
        t = tours_df[tours_df["start_s"].between(warmup_s, end_s)]
        if not t.empty:
            kpis["tours"] = int(len(t))
            kpis["total_distance_km"] = float(t["route_distance_m"].sum() / 1000.0)
            kpis["distance_per_line_m"] = float(
                t["route_distance_m"].sum() / max(t["n_lines"].sum(), 1)
            )
            kpis["mean_tour_distance_m"] = float(t["route_distance_m"].mean())
            kpis["mean_orders_per_tour"] = float(t["n_orders"].mean())
            kpis["mean_aisles_per_tour"] = float(t["n_aisles"].mean())
            picker_seconds = float(t["duration_s"].sum())
            available = (
                sim_cfg.evaluation_days
                * (sim_cfg.shift_end_hour - sim_cfg.shift_start_hour)
                * 3600.0
                * picking_cfg.n_pickers
            )
            kpis["picker_utilisation"] = picker_seconds / available
            travel_s = t["route_distance_m"].sum() / picking_cfg.walking_speed_mps
            kpis["travel_share_of_pick_time"] = travel_s / max(picker_seconds, 1.0)

    # --- the two halves of shipping, kept separate ---------------------
    if len(m):
        missed = m[~m["on_time"]]
        kpis["missed_orders"] = int(len(missed))
        for cause in ("picking", "loading"):
            share = (missed["miss_cause"] == cause).mean() if len(missed) else 0.0
            kpis[f"miss_share__{cause}"] = float(share)
        dwell = m["staging_dwell_h"].dropna()
        if len(dwell):
            kpis["mean_staging_dwell_h"] = float(dwell.mean())
            kpis["p95_staging_dwell_h"] = float(dwell.quantile(0.95))

    if not trucks_df.empty:
        tr = trucks_df[trucks_df["planned_departure_s"].between(warmup_s, end_s)]
        if not tr.empty:
            kpis["mean_dock_wait_min"] = float(tr["dock_wait_s"].mean() / 60.0)
            kpis["mean_crew_wait_min"] = float(tr["crew_wait_s"].mean() / 60.0)
            kpis["orders_rolled"] = int(tr["orders_rolled"].sum())
            kpis["rolled_picking"] = int(tr["rolled_picking"].sum())
            kpis["rolled_loading"] = int(tr["rolled_loading"].sum())
            kpis["mean_orders_per_truck"] = float(tr["orders_loaded"].mean())
            kpis["mean_loading_min"] = float(tr["loading_time_s"].mean() / 60.0)
            kpis["loading_window_used_pct"] = float(tr["window_used_pct"].mean())
            loader_seconds = float(tr["loading_time_s"].sum())
            available = (
                sim_cfg.evaluation_days
                * (sim_cfg.shift_end_hour - sim_cfg.shift_start_hour)
                * 3600.0
                * truck_cfg.n_load_teams
            )
            kpis["loader_utilisation"] = loader_seconds / max(available, 1.0)

    if not putaway_df.empty:
        p = putaway_df[putaway_df["arrival_s"].between(warmup_s, end_s)]
        if not p.empty:
            kpis["putaway_distance_per_receipt_m"] = float(p["distance_m"].mean())
            kpis["putaway_total_distance_km"] = float(p["distance_m"].sum() / 1000.0)

    if cross_train_records is not None:
        measured = [
            (s, e) for s, e in cross_train_records if warmup_s <= s <= end_s
        ]
        kpis["cross_train_helps"] = int(len(measured))
        kpis["cross_train_picker_h"] = float(sum(e - s for s, e in measured) / 3600.0)

    rep_measured = (
        [t for t in replenishment_times if warmup_s <= t <= end_s]
        if replenishment_times
        else []
    )
    proactive_measured = (
        [t for t in proactive_replen_times if warmup_s <= t <= end_s]
        if proactive_replen_times
        else []
    )
    stockout_measured = (
        [t for t in stockout_replen_times if warmup_s <= t <= end_s]
        if stockout_replen_times
        else []
    )
    cons_measured = (
        [t for t in consolidation_times if warmup_s <= t <= end_s]
        if consolidation_times
        else []
    )
    pa_measured = (
        [(s, d, w) for s, d, w in shared_putaway_records if warmup_s <= s <= end_s]
        if shared_putaway_records
        else []
    )
    kpis["replenishment_tasks"] = int(len(rep_measured))
    kpis["proactive_replenishments"] = int(len(proactive_measured))
    kpis["stockout_replenishments"] = int(len(stockout_measured))
    kpis["consolidation_events"] = int(len(cons_measured))
    kpis["shared_putaway_hours"] = float(sum(d for _, d, _ in pa_measured) / 3600.0)
    kpis["putaway_wait_mean_s"] = (
        float(sum(w for _, _, w in pa_measured) / len(pa_measured))
        if pa_measured
        else 0.0
    )

    return kpis
