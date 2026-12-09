"""Interface contract v1 between the simulation, the 3D replay and the ERP layer.

This module is the single source of truth for names: event types, column names
and the validators every producer and consumer runs. The prose version, with the
reasoning behind each choice, is ``docs/replay_contract.md``.

Three parties depend on it and none of them may redefine anything in here:

* the engine's event logger (producer of the event log),
* the replay exporter and viewer (consumer),
* the ERP document layer (consumer).

``validate_layout`` and ``validate_events`` return a list of human-readable
problems; an empty list means the artefact honours the contract. They are
deliberately strict about structure and silent about plausibility -- whether a
picker walks at a sensible speed is the simulation's business, not the
contract's.
"""

from __future__ import annotations

import json
from typing import Any

import pandas as pd

__all__ = [
    "SCHEMA_VERSION",
    "EVENT_TYPES",
    "ACTOR_KINDS",
    "WO_TYPES",
    "MISS_CAUSES",
    "EVENT_COLUMNS",
    "REQUIRED_BY_TYPE",
    "ORDER_LIFECYCLE",
    "layout_location_ids",
    "validate_layout",
    "validate_events",
]

SCHEMA_VERSION = 1

# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------

EVENT_TYPES: tuple[str, ...] = (
    "ORDER_CREATED",    # outbound delivery order enters the warehouse
    "ORDER_RELEASED",   # its wave is released for picking (derived, see docs)
    "WO_STARTED",       # a warehouse order (pick tour / putaway trip) begins
    "TASK_CONFIRMED",   # one warehouse task is done: qty moved bin -> dst_bin
    "WO_FINISHED",      # the resource is back and free
    "ORDER_STAGED",     # the complete order sits on the staging lanes
    "TU_ARRIVED",       # truck reaches the yard
    "TU_DOCKED",        # truck is at a door
    "LOADING_STARTED",  # a loading team starts on the truck
    "ORDER_LOADED",     # order is on the deck
    "TU_DEPARTED",      # truck leaves
    "ORDER_SHIPPED",    # goods issue: the order left on that truck
    "ORDER_MISSED",     # the order did not make this truck (rolled or lost)
)

ACTOR_KINDS: tuple[str, ...] = ("ORDER", "PICKER", "PUTAWAY", "LOAD_TEAM", "TU")

# Loading is not a warehouse order in the event log: the engine gives every
# order on a truck one loading moment. The ERP layer derives LOAD documents
# from LOADING_STARTED / ORDER_LOADED.
WO_TYPES: tuple[str, ...] = ("PICK", "PUTAWAY")

MISS_CAUSES: tuple[str, ...] = ("PICKING", "LOADING")

# Column name -> pandas-friendly logical type. Every column is always present;
# the ones a given event type does not use are null ("" for strings is NOT
# allowed -- null means "does not apply").
EVENT_COLUMNS: dict[str, str] = {
    "seq": "int64",         # 0..n-1, the total order of the log
    "t_s": "float64",       # seconds from the window origin; may be < 0
    "type": "string",       # one of EVENT_TYPES
    "actor_kind": "string",  # one of ACTOR_KINDS
    "actor_id": "string",   # P01, PA01, LT01, a truck id or an order id
    "order_id": "string",   # outbound delivery order
    "inbound_id": "string",  # inbound delivery (putaway only)
    "wo_id": "string",      # warehouse order: engine tour id / putaway id
    "wt_id": "string",      # warehouse task: f"{wo_id}-{n:03d}"
    "wo_type": "string",    # one of WO_TYPES
    "tu_id": "string",      # transport unit (truck)
    "bin_id": "string",     # where it happens / source bin of a task
    "dst_bin_id": "string",  # destination bin of a task
    "product_id": "string",
    "qty": "Int64",         # units, nullable
    "derived": "bool",      # True: the time was reconstructed, not simulated
    "extra": "string",      # JSON object as text, or null
}

# Columns that must be non-null for each event type.
REQUIRED_BY_TYPE: dict[str, tuple[str, ...]] = {
    "ORDER_CREATED": ("order_id", "tu_id"),
    "ORDER_RELEASED": ("order_id",),
    "WO_STARTED": ("wo_id", "wo_type", "extra"),
    "TASK_CONFIRMED": ("wo_id", "wt_id", "wo_type", "bin_id", "dst_bin_id",
                       "product_id", "qty"),
    "WO_FINISHED": ("wo_id", "wo_type"),
    "ORDER_STAGED": ("order_id", "bin_id"),
    "TU_ARRIVED": ("tu_id",),
    "TU_DOCKED": ("tu_id", "bin_id"),
    "LOADING_STARTED": ("tu_id",),
    "ORDER_LOADED": ("order_id", "tu_id"),
    "TU_DEPARTED": ("tu_id",),
    "ORDER_SHIPPED": ("order_id", "tu_id"),
    "ORDER_MISSED": ("order_id", "tu_id", "extra"),
}

# Per order, these must appear in this order whenever they appear at all.
ORDER_LIFECYCLE: tuple[str, ...] = (
    "ORDER_CREATED",
    "ORDER_RELEASED",
    "ORDER_STAGED",
    "ORDER_LOADED",
    "ORDER_SHIPPED",
)

_LAYOUT_GRID_KEYS = (
    "n_aisles", "bays_per_aisle", "sides", "levels",
    "aisle_pitch", "bay_pitch", "level_height", "cross_aisle_offset",
)
_BIN_KEYS = (
    "bin_id", "storage_type", "storage_section", "aisle", "bay", "side",
    "level", "x", "y", "z", "is_ground",
)


# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------

def layout_location_ids(layout: dict[str, Any]) -> set[str]:
    """Every id an event may put in ``bin_id`` / ``dst_bin_id``."""
    ids = {b["bin_id"] for b in layout.get("bins", [])}
    ids |= {d["bin_id"] for d in layout.get("doors", [])}
    for key in ("staging", "receiving"):
        if layout.get(key):
            ids.add(layout[key]["bin_id"])
    return ids


def validate_layout(layout: dict[str, Any]) -> list[str]:
    problems: list[str] = []
    if layout.get("schema_version") != SCHEMA_VERSION:
        problems.append(f"schema_version must be {SCHEMA_VERSION}")
    if layout.get("units") != "m":
        problems.append("units must be 'm'")

    grid = layout.get("grid", {})
    for key in _LAYOUT_GRID_KEYS:
        if key not in grid:
            problems.append(f"grid.{key} missing")

    bins = layout.get("bins", [])
    if not bins:
        problems.append("bins is empty")
    for i, b in enumerate(bins):
        missing = [k for k in _BIN_KEYS if k not in b]
        if missing:
            problems.append(f"bins[{i}] missing {missing}")
            break
    ids = [b.get("bin_id") for b in bins]
    if len(ids) != len(set(ids)):
        problems.append("bin_id values are not unique")
    if grid and all(k in grid for k in _LAYOUT_GRID_KEYS):
        expected = (grid["n_aisles"] * grid["bays_per_aisle"]
                    * grid["sides"] * grid["levels"])
        if len(bins) != expected:
            problems.append(f"expected {expected} bins from grid, found {len(bins)}")

    cross = layout.get("cross_aisles", [])
    if not cross:
        problems.append("cross_aisles is empty")
    elif [c["y"] for c in cross] != sorted(c["y"] for c in cross):
        problems.append("cross_aisles must be sorted by y")

    if not layout.get("doors"):
        problems.append("doors is empty")
    for key in ("staging", "receiving"):
        if not layout.get(key) or "bin_id" not in layout[key]:
            problems.append(f"{key}.bin_id missing")
    if "visual" not in layout:
        problems.append("visual block missing (rack depth, mid gap, ...)")
    return problems


# ---------------------------------------------------------------------------
# Event log
# ---------------------------------------------------------------------------

def _parse_extra(value: Any) -> dict[str, Any] | None:
    if value is None or (isinstance(value, float) and pd.isna(value)) or value is pd.NA:
        return {}
    try:
        parsed = json.loads(value)
    except (TypeError, ValueError):
        return None
    return parsed if isinstance(parsed, dict) else None


def validate_events(events: pd.DataFrame, layout: dict[str, Any]) -> list[str]:
    """Check an event log against the contract. Empty list = valid."""
    problems: list[str] = []

    missing_cols = [c for c in EVENT_COLUMNS if c not in events.columns]
    if missing_cols:
        return [f"missing columns: {missing_cols}"]
    if events.empty:
        return ["event log is empty"]

    # -- total order -------------------------------------------------------
    seq = events["seq"].to_numpy()
    if list(seq) != list(range(len(events))):
        problems.append("seq must be 0..n-1 in file order")
    t = events["t_s"].to_numpy(dtype=float)
    if (t[1:] < t[:-1]).any():
        problems.append("t_s must be non-decreasing in seq order")

    # -- enumerations ------------------------------------------------------
    bad = sorted(set(events["type"]) - set(EVENT_TYPES))
    if bad:
        problems.append(f"unknown event types: {bad}")
    kinds = events["actor_kind"].dropna()
    bad = sorted(set(kinds) - set(ACTOR_KINDS))
    if bad:
        problems.append(f"unknown actor_kind: {bad}")
    bad = sorted(set(events["wo_type"].dropna()) - set(WO_TYPES))
    if bad:
        problems.append(f"unknown wo_type: {bad}")

    # -- required fields per type -------------------------------------------
    for etype, required in REQUIRED_BY_TYPE.items():
        rows = events[events["type"] == etype]
        for col in required:
            n_null = int(rows[col].isna().sum())
            if n_null:
                problems.append(f"{etype}: {n_null} row(s) with null {col}")

    # -- extra is JSON ------------------------------------------------------
    extras = events["extra"].map(_parse_extra)
    if extras.isna().any():
        problems.append("extra must be null or a JSON object")
        return problems
    for idx in events.index[events["type"] == "WO_STARTED"]:
        ex = extras[idx]
        for key in ("stops", "distance_m", "duration_s"):
            if key not in ex:
                problems.append(f"WO_STARTED seq={events.at[idx, 'seq']}: extra.{key} missing")
    for idx in events.index[events["type"] == "ORDER_MISSED"]:
        ex = extras[idx]
        if ex.get("cause") not in MISS_CAUSES:
            problems.append(f"ORDER_MISSED seq={events.at[idx, 'seq']}: extra.cause invalid")
        if "new_tu_id" not in ex:
            problems.append(f"ORDER_MISSED seq={events.at[idx, 'seq']}: extra.new_tu_id missing")

    # -- locations exist ----------------------------------------------------
    known = layout_location_ids(layout)
    for col in ("bin_id", "dst_bin_id"):
        unknown = sorted(set(events[col].dropna()) - known)
        if unknown:
            problems.append(f"{col} not in layout: {unknown[:5]}")

    # -- warehouse orders are well formed ------------------------------------
    wo_rows = events[events["wo_id"].notna()]
    for wo_id, grp in wo_rows.groupby("wo_id", sort=False):
        types = list(grp["type"])
        if types.count("WO_STARTED") != 1 or types.count("WO_FINISHED") != 1:
            problems.append(f"{wo_id}: needs exactly one WO_STARTED and one WO_FINISHED")
            continue
        if types[0] != "WO_STARTED" or types[-1] != "WO_FINISHED":
            problems.append(f"{wo_id}: tasks must lie between WO_STARTED and WO_FINISHED")
        if grp["wo_type"].nunique() != 1:
            problems.append(f"{wo_id}: mixed wo_type")
        if grp["actor_id"].nunique() != 1:
            problems.append(f"{wo_id}: more than one resource")
    wt = events.loc[events["type"] == "TASK_CONFIRMED", "wt_id"]
    if wt.duplicated().any():
        problems.append("wt_id values are not unique")
    pick_tasks = events[(events["type"] == "TASK_CONFIRMED") & (events["wo_type"] == "PICK")]
    if pick_tasks["order_id"].isna().any():
        problems.append("PICK tasks must carry order_id")
    put_tasks = events[(events["type"] == "TASK_CONFIRMED") & (events["wo_type"] == "PUTAWAY")]
    if put_tasks["inbound_id"].isna().any():
        problems.append("PUTAWAY tasks must carry inbound_id")

    # -- order lifecycle ----------------------------------------------------
    rank = {name: i for i, name in enumerate(ORDER_LIFECYCLE)}
    life = events[events["type"].isin(ORDER_LIFECYCLE) & events["order_id"].notna()]
    for order_id, grp in life.groupby("order_id", sort=False):
        ranks = [rank[x] for x in grp["type"]]
        if ranks != sorted(ranks):
            problems.append(f"{order_id}: lifecycle events out of order")
        if "ORDER_CREATED" not in set(grp["type"]):
            problems.append(f"{order_id}: no ORDER_CREATED")
    first_pick = pick_tasks.groupby("order_id")["seq"].min()
    released = events[events["type"] == "ORDER_RELEASED"].set_index("order_id")["seq"]
    staged = events[events["type"] == "ORDER_STAGED"].set_index("order_id")["seq"]
    for order_id, s in first_pick.items():
        if order_id in released.index and s < released[order_id]:
            problems.append(f"{order_id}: picked before release")
        if order_id in staged.index and s > staged[order_id]:
            problems.append(f"{order_id}: picked after staging")

    return problems
