"""Thin adapter converting between simulation/generated tables and ERP schema tables."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from config import CONFIG, PickingConfig, SimulationConfig, TruckConfig
from src.erp.schema import MASTER_TABLES
from src.utils.geometry import distance_to_point

__all__ = ["from_generated", "to_engine_frames"]


def from_generated(
    tables: dict[str, pd.DataFrame],
    layout: dict[str, Any],
    *,
    scenario: str = "default",
    sim_cfg: SimulationConfig | None = None,
    picking_cfg: PickingConfig | None = None,
    truck_cfg: TruckConfig | None = None,
) -> dict[str, pd.DataFrame]:
    """Map generated/fixture simulation tables and layout into ERP master & initial documents."""
    sim_cfg = sim_cfg or CONFIG.simulation
    picking_cfg = picking_cfg or CONFIG.picking
    truck_cfg = truck_cfg or CONFIG.truck

    storage_type = pd.DataFrame(
        [
            {"storage_type": "RACK", "role": "RACK", "description": "Pallet & case pick racking"},
            {"storage_type": "STAGING", "role": "STAGING", "description": "Outbound staging lanes"},
            {"storage_type": "DOOR", "role": "DOOR", "description": "Shipping dock doors"},
            {"storage_type": "GR_ZONE", "role": "GR_ZONE", "description": "Goods-receipt zone"},
        ],
        columns=list(MASTER_TABLES["storage_type"]),
    )

    bin_rows: list[dict[str, Any]] = []
    for b in layout.get("bins", []):
        bin_rows.append(
            {
                "bin_id": str(b["bin_id"]),
                "storage_type": "RACK",
                "storage_section": str(b["storage_section"]),
                "aisle": int(b["aisle"]),
                "bay": int(b["bay"]),
                "side": str(b["side"]),
                "level": int(b["level"]),
                "x": float(b["x"]),
                "y": float(b["y"]),
                "z": float(b["z"]),
                "is_ground": bool(b["is_ground"]),
                "capacity_orders": pd.NA,
            }
        )
    for d in layout.get("doors", []):
        bin_rows.append(
            {
                "bin_id": str(d["bin_id"]),
                "storage_type": "DOOR",
                "storage_section": "AMBIENT",
                "aisle": pd.NA,
                "bay": pd.NA,
                "side": None,
                "level": pd.NA,
                "x": float(d["x"]),
                "y": float(d["y"]),
                "z": 0.0,
                "is_ground": True,
                "capacity_orders": pd.NA,
            }
        )
    st = layout.get("staging")
    if st:
        bin_rows.append(
            {
                "bin_id": str(st["bin_id"]),
                "storage_type": "STAGING",
                "storage_section": "AMBIENT",
                "aisle": pd.NA,
                "bay": pd.NA,
                "side": None,
                "level": pd.NA,
                "x": float(st["x"]),
                "y": float(st["y"]),
                "z": 0.0,
                "is_ground": True,
                "capacity_orders": int(st.get("capacity_orders", truck_cfg.staging_capacity_orders)),
            }
        )
    rc = layout.get("receiving")
    if rc:
        bin_rows.append(
            {
                "bin_id": str(rc["bin_id"]),
                "storage_type": "GR_ZONE",
                "storage_section": "AMBIENT",
                "aisle": pd.NA,
                "bay": pd.NA,
                "side": None,
                "level": pd.NA,
                "x": float(rc["x"]),
                "y": float(rc["y"]),
                "z": 0.0,
                "is_ground": True,
                "capacity_orders": pd.NA,
            }
        )

    storage_bin = pd.DataFrame(bin_rows, columns=list(MASTER_TABLES["storage_bin"]))
    for col in ("aisle", "bay", "level", "capacity_orders"):
        storage_bin[col] = pd.array(storage_bin[col].tolist(), dtype="Int64")

    # Preserve simulation distances if present so round-trip reproduces them cleanly.
    if "warehouse_slots" in tables:
        ws = tables["warehouse_slots"].set_index("slot_id")
        if "dock_distance" in ws.columns:
            storage_bin["dock_distance"] = storage_bin["bin_id"].map(ws["dock_distance"])
        if "receiving_distance" in ws.columns:
            storage_bin["receiving_distance"] = storage_bin["bin_id"].map(ws["receiving_distance"])

    cat = tables["sku_catalog"]
    product = pd.DataFrame(
        {
            "product_id": cat["sku_id"].astype(str),
            "category": cat["category"].astype(str),
            "base_uom": "EA",
            "volume_l": cat["volume_l"].astype(float),
            "weight_kg": cat["weight_kg"].astype(float),
            "unit_value": cat["unit_value"].astype(float),
            "is_cold": cat["is_cold"].astype(bool),
            "is_heavy": cat["is_heavy"].astype(bool),
        },
        columns=list(MASTER_TABLES["product"]),
    )

    assign = tables["slot_assignment"]
    fixed_bin_assignment = pd.DataFrame(
        {
            "scenario": str(scenario),
            "product_id": assign["sku_id"].astype(str),
            "bin_id": assign["slot_id"].astype(str),
        },
        columns=list(MASTER_TABLES["fixed_bin_assignment"]),
    )

    resources: list[dict[str, Any]] = []
    for i in range(picking_cfg.n_pickers):
        resources.append(
            {
                "resource_id": f"P{i + 1:02d}",
                "resource_type": "PICKER",
                "shift_start_h": float(sim_cfg.shift_start_hour),
                "shift_end_h": float(sim_cfg.shift_end_hour),
            }
        )
    for i in range(picking_cfg.n_putaway_workers):
        resources.append(
            {
                "resource_id": f"PA{i + 1:02d}",
                "resource_type": "PUTAWAY",
                "shift_start_h": float(sim_cfg.shift_start_hour),
                "shift_end_h": float(sim_cfg.shift_end_hour),
            }
        )
    for i in range(truck_cfg.n_load_teams):
        resources.append(
            {
                "resource_id": f"LT{i + 1:02d}",
                "resource_type": "LOAD_TEAM",
                "shift_start_h": float(sim_cfg.shift_start_hour),
                "shift_end_h": float(sim_cfg.shift_end_hour),
            }
        )
    resource = pd.DataFrame(resources, columns=list(MASTER_TABLES["resource"]))

    tr = tables["trucks"]
    transport_unit = pd.DataFrame(
        {
            "tu_id": tr["truck_id"].astype(str),
            "planned_departure_h": tr["planned_departure_h"].astype(float),
            "planned_arrival_h": tr["planned_arrival_h"].astype(float),
            "actual_arrival_h": tr["actual_arrival_h"].astype(float),
            "delay_h": tr["delay_h"].astype(float) if "delay_h" in tr.columns else (tr["actual_arrival_h"] - tr["planned_arrival_h"]).astype(float),
            "loading_time_h": tr["loading_time_h"].astype(float) if "loading_time_h" in tr.columns else float(truck_cfg.loading_time_mean_h),
            "capacity_orders": tr["capacity_orders"].astype(int),
            "door_bin_id": None,
            "status": "PLANNED",
        }
    )

    wave = pd.DataFrame(
        {
            "wave_id": ["WV-" + tid for tid in transport_unit["tu_id"]],
            "tu_id": transport_unit["tu_id"],
            "planned_departure_h": transport_unit["planned_departure_h"],
            "status": "CREATED",
        }
    )

    ords = tables["orders"]
    outbound_delivery_order = pd.DataFrame(
        {
            "odo_id": ords["order_id"].astype(str),
            "created_h": ords["created_h"].astype(float),
            "service_level": ords["service_level"].astype(str) if "service_level" in ords.columns else "STANDARD",
            "n_lines": ords["n_lines"].astype(int),
            "total_units": ords["total_units"].astype(int),
            "promised_tu_id": ords["truck_id"].astype(str),
            "actual_tu_id": ords["truck_id"].astype(str),
            "deadline_h": ords["deadline_h"].astype(float),
            "status": "CREATED",
            "miss_cause": None,
        }
    )

    ol = tables["order_lines"].copy()
    ol["item_no"] = ol.groupby("order_id", sort=False).cumcount() + 1
    odo_item = pd.DataFrame(
        {
            "odo_id": ol["order_id"].astype(str),
            "item_no": ol["item_no"].astype(int),
            "product_id": ol["sku_id"].astype(str),
            "qty": ol["units"].astype(int),
        }
    )

    rcpt = tables["putaway_receipts"]
    inbound_delivery = pd.DataFrame(
        {
            "inbound_id": rcpt["receipt_id"].astype(str),
            "product_id": rcpt["sku_id"].astype(str),
            "qty": rcpt["units"].astype(int),
            "arrival_h": rcpt["arrival_h"].astype(float),
            "status": "RECEIVED",
            "wo_id": None,
        }
    )

    return {
        "storage_type": storage_type,
        "storage_bin": storage_bin,
        "product": product,
        "fixed_bin_assignment": fixed_bin_assignment,
        "resource": resource,
        "transport_unit": transport_unit,
        "wave": wave,
        "outbound_delivery_order": outbound_delivery_order,
        "odo_item": odo_item,
        "inbound_delivery": inbound_delivery,
    }


def to_engine_frames(
    erp_tables: dict[str, pd.DataFrame],
    *,
    scenario: str | None = None,
    warehouse_cfg=None,
) -> dict[str, pd.DataFrame]:
    """Convert ERP master + document tables back into simulation engine input frames.

    Always recomputes ``orders["truck_idx"]`` positionally from ``trucks`` row order.
    """
    warehouse_cfg = warehouse_cfg or CONFIG.warehouse
    sb = erp_tables["storage_bin"]
    rack = sb[sb["storage_type"] == "RACK"].copy()
    rack = rack.sort_values("bin_id").reset_index(drop=True)

    xs = rack["x"].to_numpy(dtype=float)
    ys = rack["y"].to_numpy(dtype=float)
    if "dock_distance" in rack.columns and rack["dock_distance"].notna().all():
        dock_dist = rack["dock_distance"].to_numpy(dtype=float)
    else:
        dock_dist = distance_to_point(xs, ys, warehouse_cfg.dock_x, 0.0, warehouse_cfg.cross_aisle_ys)
    if "receiving_distance" in rack.columns and rack["receiving_distance"].notna().all():
        recv_dist = rack["receiving_distance"].to_numpy(dtype=float)
    else:
        recv_dist = distance_to_point(xs, ys, warehouse_cfg.receiving_x, 0.0, warehouse_cfg.cross_aisle_ys)

    warehouse_slots = pd.DataFrame(
        {
            "slot_id": rack["bin_id"].astype(str),
            "aisle": rack["aisle"].astype(int),
            "bay": rack["bay"].astype(int),
            "side": rack["side"].astype(str),
            "level": rack["level"].astype(int),
            "x": xs,
            "y": ys,
            "z": rack["z"].astype(float),
            "is_cold": rack["storage_section"].eq("COLD"),
            "is_ground": rack["is_ground"].astype(bool),
            "dock_distance": dock_dist,
            "receiving_distance": recv_dist,
        }
    )

    prod = erp_tables["product"]
    sku_catalog = pd.DataFrame(
        {
            "sku_id": prod["product_id"].astype(str),
            "category": prod["category"].astype(str),
            "is_cold": prod["is_cold"].astype(bool),
            "is_heavy": prod["is_heavy"].astype(bool),
            "volume_l": prod["volume_l"].astype(float),
            "weight_kg": prod["weight_kg"].astype(float),
            "unit_value": prod["unit_value"].astype(float),
        }
    )

    fba = erp_tables["fixed_bin_assignment"]
    if scenario is not None and "scenario" in fba.columns:
        fba = fba[fba["scenario"] == scenario]
    slot_assignment = pd.DataFrame(
        {
            "sku_id": fba["product_id"].astype(str),
            "slot_id": fba["bin_id"].astype(str),
        }
    ).reset_index(drop=True)

    tu = erp_tables["transport_unit"].reset_index(drop=True)
    trucks = pd.DataFrame(
        {
            "truck_id": tu["tu_id"].astype(str),
            "planned_departure_h": tu["planned_departure_h"].astype(float),
            "planned_arrival_h": tu["planned_arrival_h"].astype(float),
            "actual_arrival_h": tu["actual_arrival_h"].astype(float),
            "delay_h": tu["delay_h"].astype(float) if "delay_h" in tu.columns else (tu["actual_arrival_h"] - tu["planned_arrival_h"]).astype(float),
            "loading_time_h": tu["loading_time_h"].astype(float) if "loading_time_h" in tu.columns else float(CONFIG.truck.loading_time_mean_h),
            "capacity_orders": tu["capacity_orders"].astype(int),
        }
    )

    # Positional truck_idx strictly from the row order of `trucks` (contract Section 6.1).
    tu_pos = {tid: idx for idx, tid in enumerate(trucks["truck_id"])}
    tu_dep = dict(zip(trucks["truck_id"], trucks["planned_departure_h"]))

    odo = erp_tables["outbound_delivery_order"].reset_index(drop=True)
    promised = odo["promised_tu_id"].astype(str)
    missing_tu = set(promised) - set(tu_pos)
    if missing_tu:
        raise ValueError(f"Unknown promised_tu_id(s): {sorted(missing_tu)}")

    orders = pd.DataFrame(
        {
            "order_id": odo["odo_id"].astype(str),
            "day": (odo["created_h"].astype(float) // 24.0).astype(int),
            "created_h": odo["created_h"].astype(float),
            "service_level": odo["service_level"].astype(str),
            "n_lines": odo["n_lines"].astype(int),
            "total_units": odo["total_units"].astype(int),
            "truck_idx": promised.map(tu_pos).astype(int),
            "truck_id": promised,
            "truck_departure_h": promised.map(tu_dep).astype(float),
            "deadline_h": odo["deadline_h"].astype(float),
        }
    )

    items = erp_tables["odo_item"].sort_values(["odo_id", "item_no"]).reset_index(drop=True)
    order_lines = pd.DataFrame(
        {
            "order_id": items["odo_id"].astype(str),
            "sku_id": items["product_id"].astype(str),
            "units": items["qty"].astype(int),
        }
    )

    inb = erp_tables["inbound_delivery"].reset_index(drop=True)
    putaway_receipts = pd.DataFrame(
        {
            "receipt_id": inb["inbound_id"].astype(str),
            "day": (inb["arrival_h"].astype(float) // 24.0).astype(int),
            "arrival_h": inb["arrival_h"].astype(float),
            "sku_id": inb["product_id"].astype(str),
            "units": inb["qty"].astype(int),
        }
    )

    return {
        "warehouse_slots": warehouse_slots,
        "sku_catalog": sku_catalog,
        "slot_assignment": slot_assignment,
        "trucks": trucks,
        "orders": orders,
        "order_lines": order_lines,
        "putaway_receipts": putaway_receipts,
    }
