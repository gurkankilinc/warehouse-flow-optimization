# Replay and ERP interface contract — v1

Status: draft for review. Nothing in the engine has been changed yet.

This document fixes the interfaces between three pieces of work that will be
built in parallel, so that each can be written and tested without the others:

| Work package | Produces | Consumes |
|---|---|---|
| **E — event log** | `events.parquet`, `layout.json`, `run_meta.json` from a simulation run | the engine |
| **F — 3D replay** | `replay.json` and a single-file HTML viewer | `events`, `layout` |
| **G — ERP layer** | WMS-shaped master data and documents, CSV import/export | `events`, `layout`, the generated tables |

The machine-readable half of the contract is `src/replay/contract.py` (enums,
column names, `validate_layout`, `validate_events`). If this text and that
module disagree, the module wins and this text is the bug.

A complete worked example lives in `tests/fixtures/replay_mini/`. It is a
hand-scheduled day in a 96-bin warehouse, **not a simulation run**: its numbers
mean nothing about performance. F and G develop against it; E must make the
real engine produce artefacts of exactly the same shape.

## 1. Decisions this contract rests on

1. **Positioning.** An open, reproducible policy-comparison layer with a 3D
   replay and WMS-shaped data. Not a WMS, and not claimed to be the first of
   anything: commercial tools (Logivations W2MO, Simcad) cover similar ground
   behind a sales process.
2. **The viewer replays, it never simulates.** Everything it shows comes from
   the event log of a finished run.
3. **Three.js, one self-contained HTML file.** All logic that can be wrong
   lives in Python and is covered by pytest; the JavaScript only draws.
4. **The simulation's geometry is not changed.** The middle cross aisle falls
   inside the rack run (section 4.2). The viewer opens a visual gap; published
   results stay as they are and the mismatch is stated as a limitation.
5. **One week is replayed**, not the full 111-day run.
6. **The ERP layer is a thin mapping**, not a rename of the existing code.

## 2. What the engine does not know (and the replay must not pretend)

These were established by reading `src/simulation/engine.py`; each one shapes a
rule below.

| Fact | Consequence |
|---|---|
| The routed visiting order is computed and discarded (`_, distance = routing_fn(...)`). | E must keep it. It is the only source of a picker's path. |
| A tour has one duration; there is no time per stop. | Stop times are **reconstructed** (section 3.3) and flagged `derived = true`. |
| Stock per bin is not modelled; a pick never runs dry. | No "occupancy" view. Racks are coloured by pick frequency, and labelled so. |
| Every order on a truck gets the same `loaded_s`. | One `ORDER_LOADED` moment per order; no per-order loading sequence in v1. |
| Doors, staging lanes and the receiving zone have no coordinates; the dock is one point. | Their positions are drawing constants in `layout.json`, never read by the engine. |
| Loading teams and putaway workers have no identity. | E assigns ids with a counter (`LT01`, `PA01`, ...). |

## 3. Event log

### 3.1 Files

| File | Content |
|---|---|
| `events.parquet` | one row per event, columns below. The fixture ships `events.jsonl` with the same columns for readability. |
| `run_meta.json` | `schema_version`, `run_id`, `scenario`, `seed`, `window_start_s`, `window_end_s`, `n_events`, `synthetic` |
| `layout.json` | section 4 |

One set of files per (scenario, replication). `t_s` is in seconds from
`window_start_s`; it may be negative (trucks that arrive before the window).

### 3.2 Columns

Every column is always present. A column an event does not use is **null**,
never an empty string.

| Column | Type | Meaning |
|---|---|---|
| `seq` | int64 | 0..n-1, the total order of the log |
| `t_s` | float64 | time of the event; non-decreasing in `seq` |
| `type` | string | one of the 13 event types |
| `actor_kind` | string | `ORDER`, `PICKER`, `PUTAWAY`, `LOAD_TEAM`, `TU` |
| `actor_id` | string | `P01`, `PA01`, `LT01`, a truck id, or an order id |
| `order_id` | string | outbound delivery order (the engine's `order_id`) |
| `inbound_id` | string | inbound delivery (the engine's `receipt_id`) |
| `wo_id` | string | warehouse order: the engine's tour id (`T000123`) or `PA000045` |
| `wt_id` | string | warehouse task: `f"{wo_id}-{n:03d}"`, n from 1 in visiting order |
| `wo_type` | string | `PICK` or `PUTAWAY` |
| `tu_id` | string | transport unit (the engine's `truck_id`) |
| `bin_id` | string | where it happens; for a task, the source bin |
| `dst_bin_id` | string | destination bin of a task |
| `product_id` | string | the engine's `sku_id` |
| `qty` | Int64 | units |
| `derived` | bool | true when `t_s` was reconstructed rather than simulated |
| `extra` | string | a JSON object as text, or null |

### 3.3 Event types

| Type | Required non-null | Notes |
|---|---|---|
| `ORDER_CREATED` | `order_id`, `tu_id` | `tu_id` is the promised truck |
| `ORDER_RELEASED` | `order_id` | `t = max(created_s, deadline_s - release_horizon_s)`; always `derived` |
| `WO_STARTED` | `wo_id`, `wo_type`, `extra` | `extra = {"stops": [bin_id, ...], "distance_m", "duration_s"}`; pick tours add `"orders": [...]` |
| `TASK_CONFIRMED` | `wo_id`, `wt_id`, `wo_type`, `bin_id`, `dst_bin_id`, `product_id`, `qty` | PICK also needs `order_id`; PUTAWAY needs `inbound_id` |
| `WO_FINISHED` | `wo_id`, `wo_type` | the resource is free again |
| `ORDER_STAGED` | `order_id`, `bin_id` | all its lines are on the staging lanes |
| `TU_ARRIVED` | `tu_id` | yard |
| `TU_DOCKED` | `tu_id`, `bin_id` | `bin_id` is a door |
| `LOADING_STARTED` | `tu_id` | `actor_id` is the loading team |
| `ORDER_LOADED` | `order_id`, `tu_id` | |
| `TU_DEPARTED` | `tu_id` | |
| `ORDER_SHIPPED` | `order_id`, `tu_id` | goods issue |
| `ORDER_MISSED` | `order_id`, `tu_id`, `extra` | `extra = {"cause": "PICKING"|"LOADING", "new_tu_id": id or null}` |

Loading is not a warehouse order in the log. G derives LOAD documents from
`LOADING_STARTED` and `ORDER_LOADED`.

**Reconstructing pick times inside a tour.** A tour starts at `t0` and the
engine gives it a total duration `D` (which already contains congestion,
picker skill and noise). Along the routed order, with leg distances `d_i`,
walking speed `v` (`walking_speed_mps`) and handling time `h` per line
(`per_line_time_s`) from the config:

    raw_i   = d_i / v + h          for each stop i
    raw_end = d_back / v           the walk back to the dock
    k       = D / (sum(raw_i) + raw_end)
    t_i     = t0 + k * (raw_1 + ... + raw_i)

So the disturbance is spread evenly over the tour and the last task plus the
walk back lands exactly on `t0 + D`. These rows carry `derived = true`. In the
fixture `k = 1`.

### 3.4 Invariants (enforced by `validate_events`)

- `seq` is 0..n-1 and `t_s` never decreases.
- Every enum value is known; every required field for the type is present.
- Every `bin_id` / `dst_bin_id` exists in the layout (bins, doors, staging, receiving).
- Each `wo_id` has exactly one `WO_STARTED` first and one `WO_FINISHED` last,
  one `wo_type` and one resource; `wt_id` is unique in the log.
- Per order: created, released, staged, loaded, shipped appear in that order;
  no pick before release or after staging.

### 3.5 Rules for E

- The logger only appends to a list. No new `yield`, no new SimPy process, no
  random draw. It is off by default (`event_log=None`).
- Events are appended in emission order and sorted by `(t_s, emission index)`
  on export; `seq` is assigned after that sort.
- **Acceptance test:** the same seed with logging on and off gives identical
  KPIs and identical `orders` / `tours` tables.
- `layout.json` is written from the same `WarehouseConfig` object that was
  passed to the engine (the existing test fixture passes a small slot grid but
  not the matching config; that mismatch must not leak into the layout).

## 4. Layout

### 4.1 `layout.json`

```json
{
  "schema_version": 1,
  "units": "m",
  "axes": "x across aisles, y along aisles away from the dock, z up",
  "grid": {"n_aisles": 20, "bays_per_aisle": 24, "sides": 2, "levels": 3,
           "aisle_pitch": 3.0, "bay_pitch": 1.2, "level_height": 1.6,
           "cross_aisle_offset": 4.0},
  "cross_aisles": [{"name": "FRONT", "y": 0.0}, {"name": "MID", "y": 16.4},
                   {"name": "BACK", "y": 32.8}],
  "dock": {"x": 0.0, "y": 0.0},
  "visual": {"rack_depth": 1.0, "side_offset": 0.9, "bin_width": 1.1,
             "bin_height": 1.4, "cross_aisle_width": 2.4},
  "doors": [{"bin_id": "DOOR-1", "x": 1.5, "y": -6.0}],
  "staging": {"bin_id": "STAGE-01", "x": 4.5, "y": -3.0, "w": 9.0, "d": 2.0,
              "capacity_orders": 300},
  "receiving": {"bin_id": "GR-ZONE", "x": -3.0, "y": -3.0},
  "bins": [{"bin_id": "A00-B00-L-L0", "storage_type": "RACK",
            "storage_section": "COLD", "aisle": 0, "bay": 0, "side": "L",
            "level": 0, "x": 0.0, "y": 4.0, "z": 0.0, "is_ground": true}]
}
```

`bins[*].x, y, z` are the **simulation's** coordinates, copied unchanged from
`build_slots`. Left and right sides share one `x` (the aisle axis); the viewer
moves them apart by `visual.side_offset`. Everything under `visual`, `doors`,
`staging` and `receiving` is a drawing constant the engine never reads; the
values above are placeholders F may tune.

### 4.2 The middle cross aisle

Bays run without a break from y = 4.0 m in steps of 1.2 m, and the middle
cross aisle sits at y = 16.4 m — between the bays at 16.0 and 17.2. The
distance model does not care; a 3D picker would walk through a rack.

The viewer opens a gap of `g = visual.cross_aisle_width` with a monotone,
continuous map applied to **every** y it draws (bins and picker tracks alike).
For an interior cross aisle at `c`, with `y_lo` the last bay position below it
and `y_hi` the first above:

    view_y(y) = y - g/2                         if y <= y_lo
              = y + g/2                         if y >= y_hi
              = linear between those two points otherwise

The map is implemented in Python in the exporter, not in JavaScript. The
viewer states on screen that the gap is a drawing aid and that distances were
computed on the unmodified geometry.

## 5. Replay bundle (owned by F)

`replay.json` is what the viewer loads. Its exact shape is F's to finalise;
it must contain at least:

- view-space bin positions and a per-bin pick-count series for colouring;
- one track per resource: keyframes `(t, x, y)` in view space, built from the
  routed stops with the same aisle-travel rule the distance model uses
  (`app/svg_map.build_route_polyline` already does this), idle at the dock
  between warehouse orders;
- truck intervals per door, staging count over time, and the list of misses;
- a flag per keyframe segment telling the viewer whether it is derived.

## 6. ERP layer (owned by G)

### 6.1 Identifier mapping

| Existing | ERP name | Rule |
|---|---|---|
| `slot_id` | `bin_id` | identical string |
| `sku_id` | `product_id` | identical string |
| `order_id` | `odo_id` | identical string |
| `receipt_id` | `inbound_id` | identical string |
| `truck_id` | `tu_id` | identical string |
| tour id | `wo_id` | identical string |
| — | `wave_id` | `"WV-" + tu_id` (one wave per truck) |

`truck_idx` in the engine is positional. `to_engine_frames` must recompute it
from the row order of the truck table; never trust an imported value.

### 6.2 Master data

| Table | Columns | Key |
|---|---|---|
| `storage_type` | `storage_type`, `role` {RACK, STAGING, DOOR, GR_ZONE}, `description` | `storage_type` |
| `storage_bin` | `bin_id`, `storage_type`, `storage_section` {AMBIENT, COLD}, `aisle`, `bay`, `side`, `level`, `x`, `y`, `z`, `is_ground`, `capacity_orders`? | `bin_id` |
| `product` | `product_id`, `category`, `base_uom` (EA), `volume_l`, `weight_kg`, `unit_value`, `is_cold`, `is_heavy` | `product_id` |
| `fixed_bin_assignment` | `scenario`, `product_id`, `bin_id` | (`scenario`, `product_id`) |
| `resource` | `resource_id`, `resource_type` {PICKER, PUTAWAY, LOAD_TEAM}, `shift_start_h`, `shift_end_h` | `resource_id` |

Doors, the staging area and the receiving zone are `storage_bin` rows.

### 6.3 Documents and their status flow

| Table | Key | Status flow |
|---|---|---|
| `inbound_delivery` | `inbound_id` | RECEIVED → IN_PUTAWAY → PUTAWAY_DONE |
| `transport_unit` | `tu_id` | PLANNED → ARRIVED → AT_DOOR → LOADING → DEPARTED |
| `wave` | `wave_id` | CREATED → RELEASED → COMPLETED |
| `outbound_delivery_order` | `odo_id` | CREATED → RELEASED → IN_PICKING → STAGED → LOADED → GOODS_ISSUED |
| `odo_item` | (`odo_id`, `item_no`) | — |
| `warehouse_order` | `wo_id` | OPEN → IN_PROCESS → CONFIRMED; `wo_type` {PICK, PUTAWAY, LOAD} |
| `warehouse_task` | `wt_id` | OPEN → CONFIRMED; `movement_type` {GR, PUTAWAY, PICK, LOAD, GI} |

A missed order keeps its status, records `miss_cause`, keeps
`promised_tu_id` and moves `actual_tu_id` to the next truck. Confirmed
`warehouse_task` rows are the stock-movement ledger; there is no separate one.
Full column lists are in the docstring of `src/erp/schema.py` once G writes it;
they follow the table in the data-model report this contract was drawn from.

### 6.4 Out of scope for v1

Handling units, batches and expiry dates, unit-of-measure conversion,
replenishment, physical inventory, users and roles, sales orders, customers
and vendors. None of them changes a decision the simulation makes today.

### 6.5 Import / export

`import <folder> --mapping mapping.yaml` → target tables → validation report →
engine frames. Rejected rows go to `rejects.csv` with a reason; nothing is
dropped silently. Known limits, to be stated in the README rather than hidden:
a real WMS export has bin names but rarely coordinates, and the engine assumes
one bin per product.

## 7. Who may touch what

| Package | May create / edit | Must not touch |
|---|---|---|
| E | `src/replay/events.py`, `src/replay/layout.py`, the `event_log` hook in `src/simulation/engine.py`, `tests/test_event_log.py` | `app/`, `src/erp/` |
| F | `src/replay/tracks.py`, `src/replay/export.py`, `app/viewer3d/`, `tests/test_replay_export.py` | `src/simulation/`, `src/erp/` |
| G | `src/erp/`, `tests/test_erp_*.py` | `src/simulation/`, `app/` |

Nobody edits `src/replay/contract.py`, this document or the fixture. A needed
change is reported back, decided once, and applied for all three.

## 8. Acceptance per package

- **E:** logging on/off leaves KPIs and tables identical; a seeded small run
  passes `validate_events` and `validate_layout`; picked quantity per order
  equals its order lines.
- **F:** the exporter is deterministic; no track point lies inside a rack;
  each track's length matches the tour's `distance_m` before the visual map is
  applied; `view_y` is monotone and continuous; the viewer opens from a file
  with no network access.
- **G:** round trip `from_generated → to_engine_frames` reproduces the
  fixture's tables; documents built from the fixture's events match
  `expected_summary.json` (8 shipped, ORD0007 rolled to TRK0002, ORD0009 never
  shipped); every status sequence follows section 6.3.

## 9. Open points

- Final values for the drawing constants (rack depth, door and staging positions).
- Whether the full-size replay needs the bundle split by day to stay small.
- Demonstrating the import path on a real open-source WMS export (Odoo
  Community) is deferred until after the first integration.
