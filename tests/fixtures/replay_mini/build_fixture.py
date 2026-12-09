"""Build the ``replay_mini`` contract fixture.

    python tests/fixtures/replay_mini/build_fixture.py

This is NOT a run of the real simulation. It is a small, hand-scheduled day in
a 96-bin warehouse whose only purpose is to give the replay exporter, the 3D
viewer and the ERP layer one shared, internally consistent example of every
artefact in the contract (``docs/replay_contract.md``) before the engine can
produce them. No number in here says anything about warehouse performance.

What it deliberately contains:

* the same geometry flaw as the full model -- the middle cross aisle (y = 5.6)
  falls inside the rack run, between the bays at y = 5.2 and y = 6.4 -- so the
  viewer's visual gap has something to act on;
* a two-order pick tour, so batching shows up in tasks and staging;
* one order created too late for its truck: it is missed with cause PICKING
  and rolled to the next truck;
* one order with no later truck to roll to (stays unshipped);
* three putaway trips.

Everything is deterministic; the seed only places products in bins.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from src.replay.contract import (  # noqa: E402
    EVENT_COLUMNS,
    SCHEMA_VERSION,
    validate_events,
    validate_layout,
)

OUT = Path(__file__).resolve().parent
SEED = 7

# -- geometry (same formulas as src/simulation/warehouse.py) -----------------
N_AISLES, BAYS, SIDES, LEVELS = 4, 6, 2, 2
AISLE_PITCH, BAY_PITCH, LEVEL_HEIGHT, OFFSET = 3.0, 1.2, 1.6, 4.0
AISLE_LENGTH = OFFSET + BAYS * BAY_PITCH            # 11.2
CROSS_YS = (0.0, AISLE_LENGTH / 2, AISLE_LENGTH)    # 0, 5.6, 11.2
DOCK_X = 0.0
COLD_AISLES = (0,)

# -- operations --------------------------------------------------------------
WALK_SPEED = 1.0          # m/s
HANDLING_S = 15.0         # per pick line
PUTAWAY_HANDLING_S = 30.0
HOUR = 3600.0
STAGING_BIN, GR_BIN = "STAGE-01", "GR-ZONE"
DOORS = ("DOOR-1", "DOOR-2")


def build_bins() -> pd.DataFrame:
    rows = []
    for a in range(N_AISLES):
        for b in range(BAYS):
            for s in ("L", "R"):
                for lv in range(LEVELS):
                    rows.append({
                        "slot_id": f"A{a:02d}-B{b:02d}-{s}-L{lv}",
                        "aisle": a, "bay": b, "side": s, "level": lv,
                        "x": a * AISLE_PITCH,
                        "y": OFFSET + b * BAY_PITCH,
                        "z": lv * LEVEL_HEIGHT,
                        "is_cold": a in COLD_AISLES,
                        "is_ground": lv == 0,
                    })
    df = pd.DataFrame(rows)
    df["dock_distance"] = [walk(DOCK_X, 0.0, x, y) for x, y in zip(df.x, df.y)]
    df["receiving_distance"] = df["dock_distance"]
    return df.sort_values("slot_id").reset_index(drop=True)


def walk(x1: float, y1: float, x2: float, y2: float) -> float:
    """Aisle travel: change aisle only along a cross aisle."""
    if x1 == x2:
        return abs(y1 - y2)
    return min(abs(y1 - c) + abs(x1 - x2) + abs(y2 - c) for c in CROSS_YS)


def main() -> None:
    rng = np.random.default_rng(SEED)
    bins = build_bins()
    bin_xy = {r.slot_id: (r.x, r.y) for r in bins.itertuples()}

    # -- master data ---------------------------------------------------------
    skus = [f"SKU{i:04d}" for i in range(1, 13)]
    chosen = rng.choice(len(bins), size=len(skus), replace=False)
    assignment = pd.DataFrame({"sku_id": skus,
                               "slot_id": bins.slot_id.to_numpy()[np.sort(chosen)]})
    sku_bin = dict(zip(assignment.sku_id, assignment.slot_id))
    catalog = pd.DataFrame({
        "sku_id": skus,
        "category": ["GENERAL"] * 12,
        "is_cold": [sku_bin[s].startswith("A00") for s in skus],
        "is_heavy": [False] * 12,
        "volume_l": [round(float(v), 1) for v in rng.uniform(1, 20, 12)],
        "weight_kg": [round(float(v), 2) for v in rng.uniform(0.2, 8, 12)],
        "unit_value": [round(float(v), 2) for v in rng.uniform(2, 60, 12)],
    })

    trucks = pd.DataFrame({
        "truck_id": ["TRK0001", "TRK0002"],
        "planned_departure_h": [4.0, 8.0],
        "planned_arrival_h": [3.0, 7.0],
        "actual_arrival_h": [3.0, 7.0],
        "delay_h": [0.0, 0.0],
        "capacity_orders": [10, 10],
    })
    truck_ids = list(trucks.truck_id)
    dep_s = dict(zip(trucks.truck_id, trucks.planned_departure_h * HOUR))

    # (order_id, created_s, truck, [(sku, units), ...])
    order_spec = [
        ("ORD0001", 0.0, "TRK0001", [("SKU0001", 2), ("SKU0005", 1)]),
        ("ORD0002", 300.0, "TRK0001", [("SKU0002", 4), ("SKU0009", 2), ("SKU0011", 1)]),
        ("ORD0003", 600.0, "TRK0001", [("SKU0003", 1), ("SKU0004", 3)]),
        ("ORD0004", 600.0, "TRK0001", [("SKU0006", 2)]),
        ("ORD0005", 1200.0, "TRK0001", [("SKU0007", 5), ("SKU0008", 1)]),
        ("ORD0006", 1500.0, "TRK0001", [("SKU0010", 2), ("SKU0012", 2), ("SKU0001", 1)]),
        ("ORD0007", 13750.0, "TRK0001", [("SKU0002", 1), ("SKU0006", 1)]),   # too late
        ("ORD0008", 9000.0, "TRK0002", [("SKU0003", 2), ("SKU0010", 1)]),
        ("ORD0009", 28500.0, "TRK0002", [("SKU0004", 1)]),                   # never ships
    ]
    orders = pd.DataFrame([{
        "order_id": oid, "day": 0, "created_h": c / HOUR, "service_level": "SAME_DAY",
        "n_lines": len(lines), "total_units": sum(u for _, u in lines),
        "truck_idx": truck_ids.index(trk), "truck_id": trk,
        "truck_departure_h": dep_s[trk] / HOUR, "deadline_h": dep_s[trk] / HOUR,
    } for oid, c, trk, lines in order_spec])
    order_lines = pd.DataFrame([{"order_id": oid, "sku_id": s, "units": u}
                                for oid, _, _, lines in order_spec for s, u in lines])
    receipts = pd.DataFrame({
        "receipt_id": ["RCP0001", "RCP0002", "RCP0003"], "day": [0, 0, 0],
        "arrival_h": [600 / HOUR, 2400 / HOUR, 7000 / HOUR],
        "sku_id": ["SKU0005", "SKU0002", "SKU0010"], "units": [40, 60, 24],
    })

    # -- events --------------------------------------------------------------
    raw: list[tuple[float, int, dict]] = []

    def emit(t: float, etype: str, **fields) -> None:
        if "extra" in fields and fields["extra"] is not None:
            fields["extra"] = json.dumps(fields["extra"], separators=(",", ":"))
        raw.append((float(t), len(raw), {"t_s": round(float(t), 3), "type": etype, **fields}))

    created = {oid: c for oid, c, _, _ in order_spec}
    lines_of = {oid: lines for oid, _, _, lines in order_spec}
    promised = {oid: trk for oid, _, trk, _ in order_spec}
    staged_s: dict[str, float] = {}

    for oid, c, trk, _ in order_spec:
        emit(c, "ORDER_CREATED", actor_kind="ORDER", actor_id=oid, order_id=oid, tu_id=trk)
        # Release horizon is 24 h, far longer than this day: release = creation.
        emit(c, "ORDER_RELEASED", actor_kind="ORDER", actor_id=oid, order_id=oid, derived=True)

    # Pick tours: two pickers, each takes up to two released orders, EDD then FIFO.
    waiting = sorted(created, key=lambda o: (dep_s[promised[o]], created[o]))
    free_at = {"P01": 0.0, "P02": 0.0}
    tour_no = 0
    while waiting:
        picker = min(free_at, key=lambda p: (free_at[p], p))
        now = free_at[picker]
        ready = [o for o in waiting if created[o] <= now]
        if not ready:
            now = min(created[o] for o in waiting)
            ready = [o for o in waiting if created[o] <= now]
        batch = ready[:2]
        for o in batch:
            waiting.remove(o)
        tour_no += 1
        wo_id = f"T{tour_no:06d}"

        stops = [(o, s, u, sku_bin[s]) for o in batch for s, u in lines_of[o]]
        # S-shape: aisle by aisle, alternating direction.
        def key(stop):
            x, y = bin_xy[stop[3]]
            aisle = int(round(x / AISLE_PITCH))
            return (aisle, y if aisle % 2 == 0 else -y)
        stops.sort(key=key)

        legs, px, py = [], DOCK_X, 0.0
        for _, _, _, b in stops:
            x, y = bin_xy[b]
            legs.append(walk(px, py, x, y))
            px, py = x, y
        back = walk(px, py, DOCK_X, 0.0)
        distance = sum(legs) + back
        duration = distance / WALK_SPEED + HANDLING_S * len(stops)

        emit(now, "WO_STARTED", actor_kind="PICKER", actor_id=picker, wo_id=wo_id,
             wo_type="PICK",
             extra={"stops": [b for *_, b in stops], "orders": batch,
                    "distance_m": round(distance, 2), "duration_s": round(duration, 2)})
        t = now
        for n, ((o, s, u, b), leg) in enumerate(zip(stops, legs), start=1):
            t += leg / WALK_SPEED + HANDLING_S
            emit(t, "TASK_CONFIRMED", actor_kind="PICKER", actor_id=picker, wo_id=wo_id,
                 wt_id=f"{wo_id}-{n:03d}", wo_type="PICK", order_id=o, product_id=s,
                 qty=u, bin_id=b, dst_bin_id=STAGING_BIN, derived=True)
        end = now + duration
        emit(end, "WO_FINISHED", actor_kind="PICKER", actor_id=picker, wo_id=wo_id,
             wo_type="PICK")
        for o in batch:
            staged_s[o] = end
            emit(end, "ORDER_STAGED", actor_kind="ORDER", actor_id=o, order_id=o,
                 bin_id=STAGING_BIN)
        free_at[picker] = end

    # Putaway: one worker, one trip per receipt.
    pa_free = 0.0
    for n, r in enumerate(receipts.itertuples(), start=1):
        start = max(pa_free, r.arrival_h * HOUR)
        dst = sku_bin[r.sku_id]
        dist = 2 * walk(DOCK_X, 0.0, *bin_xy[dst])
        dur = dist / WALK_SPEED + PUTAWAY_HANDLING_S
        wo_id = f"PA{n:06d}"
        emit(start, "WO_STARTED", actor_kind="PUTAWAY", actor_id="PA01", wo_id=wo_id,
             wo_type="PUTAWAY", inbound_id=r.receipt_id,
             extra={"stops": [dst], "distance_m": round(dist, 2), "duration_s": round(dur, 2)})
        emit(start + dist / 2 / WALK_SPEED + PUTAWAY_HANDLING_S, "TASK_CONFIRMED",
             actor_kind="PUTAWAY", actor_id="PA01", wo_id=wo_id, wt_id=f"{wo_id}-001",
             wo_type="PUTAWAY", inbound_id=r.receipt_id, product_id=r.sku_id,
             qty=int(r.units), bin_id=GR_BIN, dst_bin_id=dst, derived=True)
        emit(start + dur, "WO_FINISHED", actor_kind="PUTAWAY", actor_id="PA01", wo_id=wo_id,
             wo_type="PUTAWAY")
        pa_free = start + dur

    # Trucks: arrive, dock, load everything staged by the cutoff, depart.
    actual = dict(promised)
    shipped: dict[str, str] = {}
    for i, trk in enumerate(truck_ids):
        dep = dep_s[trk]
        arrive, cutoff = dep - HOUR, dep - 600.0
        emit(arrive, "TU_ARRIVED", actor_kind="TU", actor_id=trk, tu_id=trk)
        emit(arrive + 120, "TU_DOCKED", actor_kind="TU", actor_id=trk, tu_id=trk,
             bin_id=DOORS[i % len(DOORS)])
        emit(arrive + 300, "LOADING_STARTED", actor_kind="LOAD_TEAM", actor_id="LT01",
             tu_id=trk)
        mine = [o for o in actual if actual[o] == trk and o not in shipped]
        for o in mine:
            if o in staged_s and staged_s[o] <= cutoff:
                emit(dep - 300, "ORDER_LOADED", actor_kind="LOAD_TEAM", actor_id="LT01",
                     order_id=o, tu_id=trk)
        emit(dep, "TU_DEPARTED", actor_kind="TU", actor_id=trk, tu_id=trk)
        for o in mine:
            if o in staged_s and staged_s[o] <= cutoff:
                shipped[o] = trk
                emit(dep, "ORDER_SHIPPED", actor_kind="ORDER", actor_id=o, order_id=o, tu_id=trk)
            else:
                nxt = truck_ids[i + 1] if i + 1 < len(truck_ids) else None
                emit(dep, "ORDER_MISSED", actor_kind="ORDER", actor_id=o, order_id=o, tu_id=trk,
                     extra={"cause": "PICKING", "new_tu_id": nxt})
                if nxt:
                    actual[o] = nxt

    raw.sort(key=lambda r: (r[0], r[1]))
    events = pd.DataFrame([r[2] for r in raw])
    for col in EVENT_COLUMNS:
        if col not in events.columns:
            events[col] = None
    events["derived"] = events["derived"].map(lambda v: v is True)
    events["seq"] = range(len(events))
    events = events[list(EVENT_COLUMNS)]
    events["qty"] = events["qty"].astype("Int64")

    # -- layout --------------------------------------------------------------
    layout = {
        "schema_version": SCHEMA_VERSION,
        "units": "m",
        "axes": "x across aisles, y along aisles away from the dock, z up",
        "grid": {"n_aisles": N_AISLES, "bays_per_aisle": BAYS, "sides": SIDES,
                 "levels": LEVELS, "aisle_pitch": AISLE_PITCH, "bay_pitch": BAY_PITCH,
                 "level_height": LEVEL_HEIGHT, "cross_aisle_offset": OFFSET},
        "cross_aisles": [{"name": n, "y": y} for n, y in zip(("FRONT", "MID", "BACK"), CROSS_YS)],
        "dock": {"x": DOCK_X, "y": 0.0},
        "visual": {
            "note": "Drawing constants only. The simulation never reads them.",
            "rack_depth": 1.0, "side_offset": 0.9, "bin_width": 1.1, "bin_height": 1.4,
            "cross_aisle_width": 2.4,
        },
        "doors": [{"bin_id": d, "x": 1.5 + 4.5 * i, "y": -6.0} for i, d in enumerate(DOORS)],
        "staging": {"bin_id": STAGING_BIN, "x": 4.5, "y": -3.0, "w": 9.0, "d": 2.0,
                    "capacity_orders": 300},
        "receiving": {"bin_id": GR_BIN, "x": -3.0, "y": -3.0},
        "bins": [{
            "bin_id": r.slot_id, "storage_type": "RACK",
            "storage_section": "COLD" if r.is_cold else "AMBIENT",
            "aisle": int(r.aisle), "bay": int(r.bay), "side": r.side, "level": int(r.level),
            "x": float(r.x), "y": float(r.y), "z": float(r.z), "is_ground": bool(r.is_ground),
        } for r in bins.itertuples()],
    }

    problems = validate_layout(layout) + validate_events(events, layout)
    if problems:
        raise SystemExit("fixture violates the contract:\n  " + "\n  ".join(problems))

    # -- write ---------------------------------------------------------------
    (OUT / "layout.json").write_text(json.dumps(layout, indent=1) + "\n", encoding="utf-8")
    events.to_json(OUT / "events.jsonl", orient="records", lines=True)
    meta = {
        "schema_version": SCHEMA_VERSION, "run_id": "replay_mini", "scenario": "fixture",
        "seed": SEED, "synthetic": True,
        "window_start_s": 0.0, "window_end_s": 8 * HOUR, "n_events": int(len(events)),
    }
    (OUT / "run_meta.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    for name, df in (("sku_catalog", catalog), ("warehouse_slots", bins), ("orders", orders),
                     ("order_lines", order_lines), ("putaway_receipts", receipts),
                     ("trucks", trucks), ("slot_assignment", assignment)):
        df.to_csv(OUT / f"{name}.csv", index=False, lineterminator="\n")

    summary = {
        "n_events": int(len(events)),
        "events_by_type": {k: int(v) for k, v in events["type"].value_counts().sort_index().items()},
        "shipped": shipped,
        "missed": [json.loads(e) | {"order_id": o, "tu_id": t} for o, t, e in
                   events.loc[events.type == "ORDER_MISSED", ["order_id", "tu_id", "extra"]]
                   .itertuples(index=False)],
        "never_shipped": sorted(set(created) - set(shipped)),
        "pick_tours": int((events.type.eq("WO_STARTED") & events.wo_type.eq("PICK")).sum()),
        "pick_tasks": int((events.type.eq("TASK_CONFIRMED") & events.wo_type.eq("PICK")).sum()),
    }
    (OUT / "expected_summary.json").write_text(json.dumps(summary, indent=1) + "\n",
                                               encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
