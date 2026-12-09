"""Layout exporter for the 3D replay and ERP contract."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from config import CONFIG, TruckConfig, WarehouseConfig
from src.replay.contract import SCHEMA_VERSION, validate_layout

__all__ = [
    "DEFAULT_VISUAL",
    "STAGING_BIN_ID",
    "RECEIVING_BIN_ID",
    "door_bin_id",
    "build_layout",
    "write_layout",
]

STAGING_BIN_ID = "STAGE-01"
RECEIVING_BIN_ID = "GR-ZONE"

DEFAULT_VISUAL: dict[str, Any] = {
    "note": "Drawing constants only. The simulation never reads them.",
    "rack_depth": 1.0,
    "side_offset": 0.9,
    "bin_width": 1.1,
    "bin_height": 1.4,
    "cross_aisle_width": 2.4,
}


def door_bin_id(door_index: int) -> str:
    """Return the canonical contract bin id for 0-based dock door index."""
    return f"DOOR-{door_index + 1}"


def _cross_aisle_names(n_cross: int) -> list[str]:
    if n_cross <= 1:
        return ["FRONT"]
    if n_cross == 2:
        return ["FRONT", "BACK"]
    if n_cross == 3:
        return ["FRONT", "MID", "BACK"]
    mids = [f"MID_{i}" for i in range(1, n_cross - 1)]
    return ["FRONT", *mids, "BACK"]


def build_layout(
    slots: pd.DataFrame,
    warehouse_cfg: WarehouseConfig | None = None,
    truck_cfg: TruckConfig | None = None,
    *,
    visual: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a contract-compliant ``layout.json`` dict from simulation config and slots."""
    warehouse_cfg = warehouse_cfg or CONFIG.warehouse
    truck_cfg = truck_cfg or CONFIG.truck

    cross_ys = warehouse_cfg.cross_aisle_ys
    names = _cross_aisle_names(len(cross_ys))

    layout: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "units": "m",
        "axes": "x across aisles, y along aisles away from the dock, z up",
        "grid": {
            "n_aisles": int(warehouse_cfg.n_aisles),
            "bays_per_aisle": int(warehouse_cfg.bays_per_aisle),
            "sides": int(warehouse_cfg.sides),
            "levels": int(warehouse_cfg.levels),
            "aisle_pitch": float(warehouse_cfg.aisle_width),
            "bay_pitch": float(warehouse_cfg.bay_depth),
            "level_height": float(warehouse_cfg.level_height),
            "cross_aisle_offset": float(warehouse_cfg.cross_aisle_offset),
        },
        "cross_aisles": [
            {"name": name, "y": float(y)} for name, y in zip(names, cross_ys)
        ],
        "dock": {"x": float(warehouse_cfg.dock_x), "y": 0.0},
        "visual": dict(DEFAULT_VISUAL if visual is None else visual),
        "doors": [
            {
                "bin_id": door_bin_id(i),
                "x": float(warehouse_cfg.dock_x + 1.5 + 4.5 * i),
                "y": -6.0,
            }
            for i in range(truck_cfg.n_docks)
        ],
        "staging": {
            "bin_id": STAGING_BIN_ID,
            "x": float(warehouse_cfg.dock_x + 4.5),
            "y": -3.0,
            "w": 9.0,
            "d": 2.0,
            "capacity_orders": int(truck_cfg.staging_capacity_orders),
        },
        "receiving": {
            "bin_id": RECEIVING_BIN_ID,
            "x": float(warehouse_cfg.receiving_x - 3.0),
            "y": -3.0,
        },
        "bins": [
            {
                "bin_id": str(r.slot_id),
                "storage_type": "RACK",
                "storage_section": "COLD" if bool(r.is_cold) else "AMBIENT",
                "aisle": int(r.aisle),
                "bay": int(r.bay),
                "side": str(r.side),
                "level": int(r.level),
                "x": float(r.x),
                "y": float(r.y),
                "z": float(r.z),
                "is_ground": bool(r.is_ground),
            }
            for r in slots.itertuples(index=False)
        ],
    }

    problems = validate_layout(layout)
    if problems:
        raise ValueError("Generated layout violates contract: " + "; ".join(problems))
    return layout


def write_layout(layout: dict[str, Any], path: Path | str) -> Path:
    """Validate and write ``layout.json`` to disk."""
    problems = validate_layout(layout)
    if problems:
        raise ValueError("Layout violates contract: " + "; ".join(problems))
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(layout, indent=2) + "\n", encoding="utf-8")
    return out
